from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import AsyncIterator, List, Optional

import pytest
from starlette.datastructures import UploadFile

from app.config import Settings
from app.services.chunker import (
    build_parallel_chunk_plan,
    reassemble_translated_chunks,
    split_sentences_preserving_abbreviations,
)
from app.services.documents import DocumentStore, StoredBlock
from app.services.engine.base import EngineHealth, TranslationTaskInput
from app.services.engine.llamacpp import LlamaCppEngine
from app.services.languages import resolve_language
from app.services.translation import TranslationService


def test_sentence_splitter_preserves_academic_abbreviations_and_decimals() -> None:
    text = (
        "Prior work by Smith et al. demonstrates strong gains (see Fig. 2 and Eq. 3.14), "
        "e.g. in low-latency reading interfaces vs. batch pipelines. "
        "Dr. J. R. Miller confirmed a 2.5x speedup! "
        "Does this generalize across scripts?"
    )
    sentences = split_sentences_preserving_abbreviations(text)
    assert len(sentences) == 3
    assert "Smith et al." in sentences[0]
    assert "Fig. 2" in sentences[0]
    assert "e.g. in low-latency" in sentences[0]
    assert sentences[1] == "Dr. J. R. Miller confirmed a 2.5x speedup!"
    assert sentences[2] == "Does this generalize across scripts?"


def test_chunk_plan_skips_short_text_and_balances_long_abstract() -> None:
    short = "Anonymous author draft | 8 November 2026"
    assert build_parallel_chunk_plan(short, max_chunks=4).chunks == [short]

    long_abstract = (
        "Reading a scientific paper across languages involves repeatedly moving between "
        "unfamiliar prose, a translation, and the original evidence. Existing translation "
        "tools provide access to translated content, but access alone does not specify how "
        "readers should request assistance. We present FusionPDF, an implemented PDF reader "
        "that turns detected paragraphs into translation targets while retaining the original "
        "page. Pointer entry or keyboard focus requests a paragraph translation near the cursor. "
        "A local service detects document regions and supplies paragraph content to a local "
        "language model engine. The same reader runs as a Chrome extension and a web app."
    )
    plan = build_parallel_chunk_plan(long_abstract, max_chunks=4)
    assert 2 <= len(plan.chunks) <= 4
    assert len(plan.separators) == len(plan.chunks) - 1
    assert all(len(c) >= 60 for c in plan.chunks)


def test_chunk_reassembly_respects_cjk_spacing_and_bullet_newlines() -> None:
    bullet_text = (
        "- First contribution introduces native PDF text extraction with ligature repair for clean input.\n"
        "- Second contribution introduces priority preemption between interactive hover and page prefetch.\n"
        "- Third contribution introduces multi-slot continuous batching across sentence groups."
    )
    plan = build_parallel_chunk_plan(bullet_text, max_chunks=3, min_split_chars=100)
    assert len(plan.chunks) == 3
    assert plan.separators == ["\n", "\n"]

    zh_joined = reassemble_translated_chunks(
        ["• 第一项贡献。", "• 第二项贡献。", "• 第三项贡献。"],
        plan.separators,
        resolve_language("Simplified Chinese"),
    )
    assert zh_joined == "• 第一项贡献。\n• 第二项贡献。\n• 第三项贡献。"

    prose_zh = reassemble_translated_chunks(
        ["这是第一句。", "这是第二句。"],
        [" "],
        resolve_language("Simplified Chinese"),
    )
    assert prose_zh == "这是第一句。这是第二句。"

    prose_fr = reassemble_translated_chunks(
        ["Voici la première phrase.", "Voici la deuxième phrase."],
        [" "],
        resolve_language("French"),
    )
    assert prose_fr == "Voici la première phrase. Voici la deuxième phrase."


def test_parallel_chunk_streaming_preserves_order_and_cancels_all_slots() -> None:
    async def scenario() -> None:
        settings = Settings.from_env({"LLAMA_PARALLEL_SLOTS": "4"})
        engine = LlamaCppEngine(settings)

        # Simulate chunk 1 finishing BEFORE chunk 0; output must still stream strictly in order 0 -> 1.
        async def fake_single_segment(
            task: TranslationTaskInput, *, cancel_event: Optional[asyncio.Event] = None
        ) -> AsyncIterator[str]:
            if "First" in task.text:
                await asyncio.sleep(0.04)
                yield "第一部分。"
            else:
                await asyncio.sleep(0.005)
                yield "第二部分。"

        engine._stream_single_segment = fake_single_segment  # type: ignore[method-assign]
        parent = TranslationTaskInput(
            text="First sentence group. Second sentence group.",
            source_language=resolve_language("English"),
            target_language=resolve_language("Simplified Chinese"),
            max_parallel_chunks=2,
        )
        pieces: List[str] = []
        async for delta in engine._stream_parallel_chunks(
            parent,
            ["First sentence group.", "Second sentence group."],
            [" "],
        ):
            pieces.append(delta)
        assert "".join(pieces) == "第一部分。第二部分。"

        # Verify cancellation propagates immediately to all parallel chunk tasks
        cancelled_chunks: List[str] = []
        all_started = asyncio.Event()
        started_count = 0

        async def slow_segment(
            task: TranslationTaskInput, *, cancel_event: Optional[asyncio.Event] = None
        ) -> AsyncIterator[str]:
            nonlocal started_count
            started_count += 1
            if started_count >= 3:
                all_started.set()
            yield "头"
            while not (cancel_event and cancel_event.is_set()):
                await asyncio.sleep(0.01)
            cancelled_chunks.append(task.text)
            raise asyncio.CancelledError()

        engine._stream_single_segment = slow_segment  # type: ignore[method-assign]
        abort_ev = asyncio.Event()

        async def consume() -> None:
            async for _ in engine._stream_parallel_chunks(
                parent,
                ["Chunk A.", "Chunk B.", "Chunk C."],
                [" ", " "],
                cancel_event=abort_ev,
            ):
                await asyncio.wait_for(all_started.wait(), timeout=2.0)
                abort_ev.set()

        with pytest.raises(asyncio.CancelledError):
            await consume()
        assert len(cancelled_chunks) == 3

    asyncio.run(scenario())


def test_multislot_scheduler_runs_concurrent_p1_and_preempts_all_for_p0(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    class MultiSlotFakeEngine:
        parallel_slots = 4

        def __init__(self) -> None:
            self.active_count = 0
            self.peak_p1_concurrency = 0
            self.all_four_p1_running = asyncio.Event()
            self.hold_p1 = asyncio.Event()
            self.preempted_count = 0
            self.p0_max_chunks_seen = 0

        @property
        def model_id(self) -> str:
            return "fake-4slot-gguf"

        @property
        def is_configured(self) -> bool:
            return True

        async def ensure_ready(self) -> None:
            return None

        async def shutdown(self) -> None:
            return None

        async def health_check(self) -> EngineHealth:
            return EngineHealth(ok=True, model=self.model_id, message="OK")

        async def stream_translate(
            self,
            task: TranslationTaskInput,
            *,
            cancel_event: Optional[asyncio.Event] = None,
        ) -> AsyncIterator[str]:
            if task.text.startswith("P0-TARGET"):
                self.p0_max_chunks_seen = task.max_parallel_chunks
                yield f"P0译:{task.text}"
                return

            if task.text.startswith("SEED"):
                yield f"译:{task.text}"
                return

            self.active_count += 1
            self.peak_p1_concurrency = max(self.peak_p1_concurrency, self.active_count)
            if self.active_count >= 4:
                self.all_four_p1_running.set()
            try:
                while not self.hold_p1.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        self.preempted_count += 1
                        raise asyncio.CancelledError()
                    await asyncio.sleep(0.01)
                yield f"P1译:{task.text}"
            finally:
                self.active_count -= 1

    async def scenario() -> None:
        settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
        store = DocumentStore(settings)
        engine = MultiSlotFakeEngine()
        service = TranslationService(settings, store, engine=engine)

        blocks = [
            StoredBlock(
                block_id="00000000-0000-4000-8000-000000000100",
                page=1,
                bbox=[10, 10, 100, 30],
                confidence=0.99,
                text="SEED block zero",
                detected_language="en",
            )
        ]
        for idx in range(1, 5):
            blocks.append(
                StoredBlock(
                    block_id=f"00000000-0000-4000-8000-{100 + idx:012d}",
                    page=1,
                    bbox=[10, idx * 30, 100, idx * 30 + 20],
                    confidence=0.99,
                    text=f"P1 background paragraph {idx}",
                    detected_language="en",
                )
            )
        p0_block = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000200",
            page=2,
            bbox=[10, 10, 100, 30],
            confidence=0.99,
            text="P0-TARGET hovered paragraph on page two",
            detected_language="en",
        )

        upload = UploadFile(filename="multi.pdf", file=io.BytesIO(pdf_bytes))
        meta = await store.create_from_upload(upload)
        store.replace_blocks_for_pages(meta.document_id, [1, 2], blocks + [p0_block])

        try:
            # Hover SEED block on page 1 -> enqueues 4 P1 blocks concurrently across all 4 workers!
            await service.translate_blocks(
                meta.document_id, [blocks[0].block_id], target_language="Simplified Chinese"
            )
            await asyncio.wait_for(engine.all_four_p1_running.wait(), timeout=2.0)
            assert engine.peak_p1_concurrency == 4

            # Hover P0 block on page 2 -> must preempt ALL 4 active P1 workers immediately!
            res = await asyncio.wait_for(
                service.translate_blocks(
                    meta.document_id, [p0_block.block_id], target_language="Simplified Chinese"
                ),
                timeout=2.0,
            )
            assert res[0].text == f"P0译:{p0_block.text}"
            assert engine.p0_max_chunks_seen == 4
            assert engine.preempted_count == 4

            # Release P1 hold -> all 4 preempted P1 blocks automatically resume and populate cache!
            engine.hold_p1.set()
            for _ in range(50):
                if service.scheduler.cache_size >= 6:
                    break
                await asyncio.sleep(0.02)
            assert service.scheduler.cache_size == 6
        finally:
            engine.hold_p1.set()
            await service.shutdown()

    asyncio.run(scenario())
