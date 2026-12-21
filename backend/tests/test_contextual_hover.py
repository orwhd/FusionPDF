from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import AsyncIterator, List, Optional

import fitz
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from app.config import Settings
from app.main import create_app
from app.services.context_builder import ArticleContextBuilder
from app.services.documents import DocumentStore, StoredBlock
from app.services.engine.base import EngineHealth, TranslationTaskInput
from app.services.extractor import BlockExtractor
from app.services.layout import LayoutBlock
from app.services.translation import TranslationService


class RecordingContextEngine:
    def __init__(self) -> None:
        self.recorded_tasks: List[TranslationTaskInput] = []

    @property
    def model_id(self) -> str:
        return "context-recording-gguf"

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
        self.recorded_tasks.append(task)
        if task.mode == "word":
            yield f"词义({task.text})"
        else:
            yield f"段落译文({task.text})"


def test_word_box_extraction_strips_punctuation_and_rejoins_hyphenated_wraps() -> None:
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 60), "Large (RAG) models [12] knowl-", fontsize=12)
    page.insert_text((40, 80), "edge marginalize, accurately.", fontsize=12)
    try:
        extractor = BlockExtractor()
        result = extractor.extract_from_page(page, (30.0, 40.0, 360.0, 110.0))
        assert result.mode == "native_text"
        words = [w.text for w in result.words]
        # Citation [12] is stripped; punctuation around (RAG) and marginalize, is stripped;
        # knowl- + edge on consecutive lines are both linked to "knowledge".
        assert "RAG" in words
        assert "marginalize" in words
        assert "accurately" in words
        assert "12" not in words
        assert words.count("knowledge") == 2
        for wb in result.words:
            assert 30.0 <= wb.bbox[0] < wb.bbox[2] <= 360.0
            assert 40.0 <= wb.bbox[1] < wb.bbox[3] <= 110.0
    finally:
        doc.close()


def test_article_context_builder_attaches_title_neighbors_and_enclosing_sentence(
    tmp_path: Path,
) -> None:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (60, 70),
        "Support Vector Machines for Nonlinear Kernel Learning",
        fontsize=18,
    )
    page.insert_text(
        (60, 120),
        "This paper studies convex optimization in reproducing Hilbert spaces.",
        fontsize=11,
    )
    page.insert_text(
        (60, 170),
        "First sentence introduces dual variables. We map features via a Gaussian kernel into high dimensions.",
        fontsize=11,
    )
    page.insert_text(
        (60, 220),
        "Subsequent experiments evaluate margin generalization bounds.",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    async def scenario() -> None:
        settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
        store = DocumentStore(settings)
        upload = UploadFile(filename="svm_paper.pdf", file=io.BytesIO(pdf_bytes))
        meta = await store.create_from_upload(upload)

        b1 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000101",
            page=1,
            bbox=[55, 105, 560, 135],
            confidence=0.95,
            text="This paper studies convex optimization in reproducing Hilbert spaces.",
        )
        b2 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000102",
            page=1,
            bbox=[55, 155, 560, 185],
            confidence=0.95,
            text="First sentence introduces dual variables. We map features via a Gaussian kernel into high dimensions.",
        )
        b3 = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000103",
            page=1,
            bbox=[55, 205, 560, 235],
            confidence=0.95,
            text="Subsequent experiments evaluate margin generalization bounds.",
        )
        store.replace_blocks_for_pages(meta.document_id, [1], [b1, b2, b3])

        builder = ArticleContextBuilder(store)
        para_ctx = builder.build_context(meta.document_id, b2, mode="paragraph")
        assert "Support Vector Machines for Nonlinear Kernel Learning" in para_ctx
        assert "Preceding paragraph:" in para_ctx
        assert "reproducing Hilbert spaces" in para_ctx
        assert "Following paragraph:" in para_ctx
        assert "margin generalization bounds" in para_ctx

        word_ctx = builder.build_context(
            meta.document_id, b2, mode="word", focus_word="kernel"
        )
        assert "Support Vector Machines for Nonlinear Kernel Learning" in word_ctx
        assert "Enclosing sentence:" in word_ctx
        assert "Gaussian kernel" in word_ctx

    asyncio.run(scenario())


def test_v2_layout_and_contextual_word_vs_paragraph_translation(
    tmp_path: Path,
) -> None:
    doc = fitz.open()
    page = doc.new_page(width=500, height=500)
    page.insert_text((48, 60), "Operating System Kernel Isolation", fontsize=18)
    page.insert_text(
        (48, 120),
        "System calls transition execution privilege into the kernel safely.",
        fontsize=12,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    extractor = BlockExtractor()

    class RealWordLayoutService:
        def analyze(self, document_id, pdf_path, page_numbers, output_dir):
            blocks = []
            with fitz.open(pdf_path) as pdf:
                for pno in page_numbers:
                    bbox = (40.0, 100.0, 460.0, 145.0)
                    extracted = extractor.extract_from_page(pdf[pno - 1], bbox)
                    blocks.append(
                        LayoutBlock(
                            block_id=f"00000000-0000-4000-8000-{pno:012d}",
                            page=pno,
                            label="text",
                            bbox=bbox,
                            confidence=0.98,
                            text=extracted.text,
                            extraction_mode=extracted.mode,
                            detected_language=extracted.detected_language,
                            words=extracted.words,
                        )
                    )
            return blocks

    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "ENABLE_PAGE_PREFETCH": "false",
        }
    )
    engine = RecordingContextEngine()
    app = create_app(settings=settings, layout_service=RealWordLayoutService())
    app.state.services.translation = TranslationService(
        settings, app.state.services.documents, engine=engine
    )

    with TestClient(app) as client:
        upload_res = client.post(
            "/api/v1/documents",
            files={"file": ("os_paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_res.status_code == 201
        doc_id = upload_res.json()["document_id"]

        layout_res = client.post(
            f"/api/v2/documents/{doc_id}/text-blocks",
            json={"pages": [1]},
        )
        assert layout_res.status_code == 200
        block = layout_res.json()["blocks"][0]
        word_texts = [w["text"] for w in block["words"]]
        assert "kernel" in word_texts
        assert "privilege" in word_texts

        # 1. Word hover translation
        word_res = client.post(
            f"/api/v2/documents/{doc_id}/translations",
            json={
                "block_ids": [block["block_id"]],
                "target_language": "Simplified Chinese",
                "mode": "word",
                "word": "kernel",
            },
        )
        assert word_res.status_code == 200
        assert word_res.json()["mode"] == "word"
        assert word_res.json()["word"] == "kernel"
        assert word_res.json()["translations"][0]["text"] == "词义(kernel)"

        # 2. Paragraph edge hover translation (must NOT collide with cached word translation!)
        para_res = client.post(
            f"/api/v2/documents/{doc_id}/translations",
            json={
                "block_ids": [block["block_id"]],
                "target_language": "Simplified Chinese",
                "mode": "paragraph",
            },
        )
        assert para_res.status_code == 200
        assert para_res.json()["mode"] == "paragraph"
        assert para_res.json()["translations"][0]["text"].startswith("段落译文(System calls")

        assert len(engine.recorded_tasks) == 2
        word_task, para_task = engine.recorded_tasks
        assert word_task.mode == "word"
        assert word_task.text == "kernel"
        assert "Operating System Kernel Isolation" in word_task.context_text
        assert "System calls transition execution privilege" in word_task.context_text

        assert para_task.mode == "paragraph"
        assert "Operating System Kernel Isolation" in para_task.context_text

        # Missing word in word mode returns 400 invalid_request
        bad_res = client.post(
            f"/api/v2/documents/{doc_id}/translations",
            json={
                "block_ids": [block["block_id"]],
                "target_language": "Simplified Chinese",
                "mode": "word",
            },
        )
        assert bad_res.status_code == 400
        assert bad_res.json()["error"]["code"] == "invalid_request"


def test_v2_web_translation_endpoint_attaches_article_context_and_isolates_cache(
    tmp_path: Path,
) -> None:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "ENABLE_PAGE_PREFETCH": "false",
        }
    )
    engine = RecordingContextEngine()
    app = create_app(settings=settings)
    app.state.services.translation = TranslationService(
        settings, app.state.services.documents, engine=engine
    )

    base_payload = {
        "target_language": "Simplified Chinese",
        "page_url": "https://example.org/ml/svm-guide",
        "page_title": "Support Vector Machines and Kernel Tricks",
        "article_summary": "A concise guide to nonlinear margin classifiers in reproducing Hilbert spaces.",
        "paragraph_text": "First we normalize inputs. We map input vectors using a radial basis function kernel into high dimensions.",
        "prev_paragraph": "Linear models struggle on non-separable manifolds.",
        "next_paragraph": "Cross-validation selects the optimal bandwidth parameter.",
    }

    with TestClient(app) as client:
        # 1. Word hover on webpage
        word_res = client.post(
            "/api/v2/web/translations",
            json={
                **base_payload,
                "mode": "word",
                "word": "kernel",
                "text": "kernel",
            },
        )
        assert word_res.status_code == 200
        assert word_res.json() == {
            "target_language": "Simplified Chinese",
            "mode": "word",
            "word": "kernel",
            "text": "词义(kernel)",
        }

        # 2. Paragraph edge hover on the exact same webpage paragraph
        para_res = client.post(
            "/api/v2/web/translations",
            json={
                **base_payload,
                "mode": "paragraph",
                "text": base_payload["paragraph_text"],
            },
        )
        assert para_res.status_code == 200
        assert para_res.json()["mode"] == "paragraph"
        assert para_res.json()["text"].startswith("段落译文(First we normalize")

        # 3. Repeat word hover must hit cache (engine still called only twice)
        word_cached = client.post(
            "/api/v2/web/translations",
            json={
                **base_payload,
                "mode": "word",
                "word": "kernel",
                "text": "kernel",
            },
        )
        assert word_cached.status_code == 200
        assert word_cached.json()["text"] == "词义(kernel)"

        assert len(engine.recorded_tasks) == 2
        word_task, para_task = engine.recorded_tasks
        assert word_task.mode == "word"
        assert "Support Vector Machines and Kernel Tricks" in word_task.context_text
        assert "Enclosing sentence:" in word_task.context_text
        assert "radial basis function kernel" in word_task.context_text

        assert para_task.mode == "paragraph"
        assert "Support Vector Machines and Kernel Tricks" in para_task.context_text
        assert "Preceding paragraph:" in para_task.context_text
        assert "Following paragraph:" in para_task.context_text

        # 4. Under-word sentence translation for two different sentences in the same paragraph
        sent1_res = client.post(
            "/api/v2/web/translations",
            json={
                **base_payload,
                "mode": "sentence",
                "word": "normalize",
                "text": "First we normalize inputs.",
            },
        )
        assert sent1_res.status_code == 200
        assert sent1_res.json()["mode"] == "sentence"
        assert sent1_res.json()["text"] == "段落译文(First we normalize inputs.)"

        sent2_res = client.post(
            "/api/v2/web/translations",
            json={
                **base_payload,
                "mode": "sentence",
                "word": "kernel",
                "text": "We map input vectors using a radial basis function kernel into high dimensions.",
            },
        )
        assert sent2_res.status_code == 200
        assert sent2_res.json()["mode"] == "sentence"
        assert sent2_res.json()["text"].startswith("段落译文(We map input vectors")
        assert len(engine.recorded_tasks) == 4
        assert engine.recorded_tasks[2].mode == "sentence"
        assert "Surrounding paragraph context:" in engine.recorded_tasks[2].context_text
        assert "First we normalize inputs." not in engine.recorded_tasks[2].context_text
        assert engine.recorded_tasks[3].text.startswith("We map input vectors")


def test_hymt_word_guard_falls_back_cleanly_on_leaked_sentence_or_truncation() -> None:
    from app.services.engine.llamacpp import (
        LlamaCppEngine,
        _TruncatedOutputSignal,
        _looks_like_leaked_sentence,
    )
    from app.services.languages import resolve_language

    assert _looks_like_leaked_sentence("提供工具 表面可能的问题", "surface", target_is_zh=True)
    assert _looks_like_leaked_sentence("将概率模型边际化", "marginalize", target_is_zh=True)
    assert not _looks_like_leaked_sentence("核函数", "kernel", target_is_zh=True)
    assert not _looks_like_leaked_sentence("人工", "Human", target_is_zh=True)

    async def scenario() -> None:
        settings = Settings.from_env({"LOCAL_MT_PROFILE": "hy-mt"})
        engine = LlamaCppEngine(settings)

        calls = 0

        async def fake_chat(payload, *, cancel_event=None, allow_truncated=False):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Simulate model hitting max_tokens by translating the enclosing sentence
                yield "人类参与只有在我们理解评审人员"
                raise _TruncatedOutputSignal()
            yield "人类"

        engine._stream_chat_completions = fake_chat  # type: ignore[method-assign]
        task = TranslationTaskInput(
            text="Human",
            source_language=resolve_language("English"),
            target_language=resolve_language("Simplified Chinese"),
            context_text="Document title: Review Policy\nEnclosing sentence: Human involvement provides a safeguard.",
            mode="word",
            focus_word="Human",
        )
        out = []
        async for piece in engine._stream_word_with_guard(task):
            out.append(piece)
        assert "".join(out) == "人类"
        assert calls == 2

    asyncio.run(scenario())


def test_hymt_sentence_prompt_excludes_prose_context_and_guards_leakage() -> None:
    from app.services.engine.llamacpp import (
        LlamaCppEngine,
        _looks_like_leaked_context,
    )
    from app.services.languages import resolve_language

    source_sentence = (
        "The checks were developed and measured retrospectively against the CHI 2026 cycle."
    )
    rich_context = (
        "Document title: How have we tested it? - CHI 2026\n"
        "Surrounding paragraph context: Deterministic checks were measured on the full analysis "
        "corpus of 6,286 submissions (6730 minus conflicted submissions for the tool developers). "
        "Checks that involve a model were measured on an enriched sample of 744 papers..."
    )
    leaked_output = (
        "这些检查是在6 286篇提交物的完整分析语料库上回顾性开发并测量的（6730减去工具开发者之间的冲突提交物）。"
        "在一个由744篇论文组成的丰富样本中测量了涉及模型的检查，这些论文包括所有……"
    )
    clean_output = "这些检查是回顾性地针对CHI 2026周期开发和测量的。"

    assert _looks_like_leaked_context(
        leaked_output, source_sentence, rich_context, target_is_zh=True
    )
    assert not _looks_like_leaked_context(
        clean_output, source_sentence, rich_context, target_is_zh=True
    )

    settings = Settings.from_env({"LOCAL_MT_PROFILE": "hy-mt"})
    engine = LlamaCppEngine(settings)
    task = TranslationTaskInput(
        text=source_sentence,
        source_language=resolve_language("English"),
        target_language=resolve_language("Simplified Chinese"),
        context_text=rich_context,
        mode="sentence",
        focus_word="checks",
    )
    payload = engine._build_standard_chat_payload(task)
    prompt_text = payload["messages"][0]["content"]
    assert "How have we tested it? - CHI 2026" in prompt_text
    assert "6,286" not in prompt_text
    assert "744" not in prompt_text
    assert source_sentence in prompt_text

    from app.services.context_builder import extract_exact_sentence

    assert (
        extract_exact_sentence("I want to shop; I want to sleep;", "sleep")
        == "I want to sleep"
    )
    assert (
        extract_exact_sentence("我想购物；我想睡觉；", "睡觉")
        == "我想睡觉"
    )


