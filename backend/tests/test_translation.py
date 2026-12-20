from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import AsyncIterator, List, Optional

import pytest
from starlette.datastructures import UploadFile

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services.documents import DocumentStore, StoredBlock
from app.services.engine.base import EngineHealth, TranslationTaskInput
from app.services.engine.llamacpp import LlamaCppEngine
from app.services.languages import resolve_language
from app.services.translation import TranslationService


class ControllableFakeEngine:
    def __init__(self) -> None:
        self.calls: List[str] = []
        self.aborted_texts: List[str] = []
        self.block_gates: dict[str, asyncio.Event] = {}
        self.started_events: dict[str, asyncio.Event] = {}

    @property
    def model_id(self) -> str:
        return "fake-local-gguf"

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
        self.calls.append(task.text)
        started = self.started_events.get(task.text)
        if started is not None:
            started.set()

        yield f"[{task.source_language.gemma_code}->{task.target_language.gemma_code}] "

        gate = self.block_gates.get(task.text)
        if gate is not None:
            while not gate.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    self.aborted_texts.append(task.text)
                    raise asyncio.CancelledError()
                await asyncio.sleep(0.01)

        if cancel_event is not None and cancel_event.is_set():
            self.aborted_texts.append(task.text)
            raise asyncio.CancelledError()

        yield f"译:{task.text}"


async def _seed_document(
    store: DocumentStore, pdf_bytes: bytes, blocks: List[StoredBlock]
) -> str:
    upload = UploadFile(filename="paper.pdf", file=io.BytesIO(pdf_bytes))
    metadata = await store.create_from_upload(upload)
    pages = sorted({b.page for b in blocks})
    store.replace_blocks_for_pages(metadata.document_id, pages, blocks)
    return metadata.document_id


def test_p0_hover_preempts_inflight_p1_prefetch_and_resumes_p1(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    async def scenario() -> None:
        settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
        store = DocumentStore(settings)
        engine = ControllableFakeEngine()
        service = TranslationService(settings, store, engine=engine)

        b1 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000001",
            page=1,
            bbox=[10, 10, 100, 40],
            confidence=0.95,
            text="First English paragraph on page one.",
            detected_language="en",
        )
        b2 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000002",
            page=1,
            bbox=[10, 50, 100, 80],
            confidence=0.95,
            text="Second English paragraph on page one.",
            detected_language="en",
        )
        b3 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000003",
            page=1,
            bbox=[10, 90, 100, 120],
            confidence=0.95,
            text="Third English paragraph on page one.",
            detected_language="en",
        )
        doc_id = await _seed_document(store, pdf_bytes, [b1, b2, b3])

        b2_started = asyncio.Event()
        b2_gate = asyncio.Event()
        engine.started_events[b2.text] = b2_started
        engine.block_gates[b2.text] = b2_gate

        # Hover b1 -> finishes immediately and automatically enqueues b2 & b3 in P1!
        first_res = await service.translate_blocks(
            doc_id, [b1.block_id], target_language="Simplified Chinese"
        )
        assert first_res[0].text == f"[en->zh] 译:{b1.text}"

        # Wait until P1 starts working on b2 (held open by b2_gate)
        await asyncio.wait_for(b2_started.wait(), timeout=2.0)

        # Now user hovers b3 (P0)! b2 (P1) must be preempted immediately so b3 finishes without waiting on b2_gate!
        hover_b3 = await asyncio.wait_for(
            service.translate_blocks(
                doc_id, [b3.block_id], target_language="Simplified Chinese"
            ),
            timeout=2.0,
        )
        assert hover_b3[0].text == f"[en->zh] 译:{b3.text}"
        assert b2.text in engine.aborted_texts

        # Unblock b2_gate so preempted P1 b2 finishes in background and populates cache
        b2_gate.set()
        for _ in range(50):
            if service.scheduler.cache_size >= 3:
                break
            await asyncio.sleep(0.02)

        assert service.scheduler.cache_size == 3
        calls_before = len(engine.calls)
        cached_b2 = await service.translate_blocks(
            doc_id, [b2.block_id], target_language="Simplified Chinese"
        )
        assert cached_b2[0].text == f"[en->zh] 译:{b2.text}"
        assert len(engine.calls) == calls_before

        await service.shutdown()

    asyncio.run(scenario())


def test_client_disconnect_aborts_p0_without_caching_partial_output(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    async def scenario() -> None:
        settings = Settings.from_env(
            {
                "BACKEND_DATA_DIR": str(tmp_path / "data"),
                "ENABLE_PAGE_PREFETCH": "false",
            }
        )
        store = DocumentStore(settings)
        engine = ControllableFakeEngine()
        service = TranslationService(settings, store, engine=engine)

        b1 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000011",
            page=1,
            bbox=[10, 10, 100, 40],
            confidence=0.95,
            text="Slow paragraph aborted when mouse leaves.",
            detected_language="en",
        )
        doc_id = await _seed_document(store, pdf_bytes, [b1])
        started = asyncio.Event()
        gate = asyncio.Event()
        engine.started_events[b1.text] = started
        engine.block_gates[b1.text] = gate

        disconnected = False

        async def is_disconnected() -> bool:
            return disconnected

        try:
            task = asyncio.create_task(
                service.translate_blocks(
                    doc_id,
                    [b1.block_id],
                    target_language="Japanese",
                    is_disconnected=is_disconnected,
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            disconnected = True

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)

            for _ in range(20):
                if b1.text in engine.aborted_texts:
                    break
                await asyncio.sleep(0.02)

            assert b1.text in engine.aborted_texts
            assert service.scheduler.cache_size == 0
        finally:
            await service.shutdown()

    asyncio.run(scenario())


def test_needs_fallback_block_raises_empty_content_in_phase1(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    async def scenario() -> None:
        settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
        store = DocumentStore(settings)
        engine = ControllableFakeEngine()
        service = TranslationService(settings, store, engine=engine)

        scanned_block = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000099",
            page=1,
            bbox=[10, 10, 100, 40],
            confidence=0.9,
            text="",
            extraction_mode="needs_fallback",
            fallback_reason="empty_text_layer",
        )
        doc_id = await _seed_document(store, pdf_bytes, [scanned_block])

        with pytest.raises(ApiError) as exc_info:
            await service.translate_blocks(
                doc_id, [scanned_block.block_id], target_language="Simplified Chinese"
            )
        assert exc_info.value.code == ErrorCode.PROVIDER_EMPTY_CONTENT
        await service.shutdown()

    asyncio.run(scenario())


def test_immediate_rehover_after_abort_starts_fresh_job_instead_of_joining_dying_job(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    async def scenario() -> None:
        settings = Settings.from_env(
            {
                "BACKEND_DATA_DIR": str(tmp_path / "data"),
                "ENABLE_PAGE_PREFETCH": "false",
            }
        )
        store = DocumentStore(settings)

        attempt = 0
        first_started = asyncio.Event()
        allow_first_abort_unwind = asyncio.Event()

        class DelayedUnwindEngine(ControllableFakeEngine):
            async def stream_translate(self, task, *, cancel_event=None):
                nonlocal attempt
                attempt += 1
                current_attempt = attempt
                if current_attempt == 1:
                    first_started.set()
                    while not (cancel_event and cancel_event.is_set()):
                        await asyncio.sleep(0.01)
                    # Simulate 40ms socket teardown delay while a 2nd hover arrives!
                    await allow_first_abort_unwind.wait()
                    raise asyncio.CancelledError()
                yield "Second hover clean translation"

        engine = DelayedUnwindEngine()
        service = TranslationService(settings, store, engine=engine)
        b1 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000077",
            page=1,
            bbox=[10, 10, 100, 40],
            confidence=0.95,
            text="Paragraph hovered twice rapidly.",
            detected_language="en",
        )
        doc_id = await _seed_document(store, pdf_bytes, [b1])

        try:
            first_disconnected = False
            req1 = asyncio.create_task(
                service.translate_blocks(
                    doc_id,
                    [b1.block_id],
                    target_language="Simplified Chinese",
                    is_disconnected=lambda: first_disconnected,
                )
            )
            await asyncio.wait_for(first_started.wait(), timeout=2.0)
            first_disconnected = True
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(req1, timeout=2.0)

            # Immediately start 2nd hover BEFORE 1st job has finished unwinding!
            req2 = asyncio.create_task(
                service.translate_blocks(
                    doc_id,
                    [b1.block_id],
                    target_language="Simplified Chinese",
                    is_disconnected=lambda: False,
                )
            )
            await asyncio.sleep(0.02)
            allow_first_abort_unwind.set()

            res2 = await asyncio.wait_for(req2, timeout=2.0)
            assert res2[0].text == "Second hover clean translation"
        finally:
            allow_first_abort_unwind.set()
            await service.shutdown()

    asyncio.run(scenario())


def test_llamacpp_payload_builders_cover_translategemma_and_hymt() -> None:
    gemma_settings = Settings.from_env({"LOCAL_MT_PROFILE": "translategemma"})
    gemma_engine = LlamaCppEngine(gemma_settings)
    task = TranslationTaskInput(
        text="Attention is all you need.",
        source_language=resolve_language("English"),
        target_language=resolve_language("German"),
    )

    structured = gemma_engine._build_translategemma_structured_payload(task)
    assert structured["messages"][0]["content"][0] == {
        "type": "text",
        "source_lang_code": "en",
        "target_lang_code": "de",
        "text": "Attention is all you need.",
    }

    raw = gemma_engine._build_translategemma_raw_payload(task)
    assert "English (en) to German (de) translator" in raw["prompt"]
    assert "<start_of_turn>model\n" in raw["prompt"]

    hymt_settings = Settings.from_env({"LOCAL_MT_PROFILE": "hy-mt"})
    hymt_engine = LlamaCppEngine(hymt_settings)
    zh_payload = hymt_engine._build_standard_chat_payload(
        TranslationTaskInput(
            text="Attention is all you need.",
            source_language=resolve_language("English"),
            target_language=resolve_language("Simplified Chinese"),
        )
    )
    assert "将以下文本翻译为中文" in zh_payload["messages"][0]["content"]

    fr_payload = hymt_engine._build_standard_chat_payload(
        TranslationTaskInput(
            text="Attention is all you need.",
            source_language=resolve_language("English"),
            target_language=resolve_language("French"),
        )
    )
    assert "Translate the following segment into French" in fr_payload["messages"][0]["content"]
