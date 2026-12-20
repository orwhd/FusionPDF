from __future__ import annotations

from pathlib import Path

import fitz

from app.services.extractor import BlockExtractor
from app.services.languages import (
    detect_source_language,
    is_same_language,
    resolve_language,
)


def test_multilingual_detection_covers_scripts_and_european_languages() -> None:
    assert detect_source_language(
        "Large pre-trained language models store factual knowledge in parameters."
    ).gemma_code == "en"
    assert detect_source_language(
        "大型预训练语言模型可以在参数中存储事实性知识，但难以精确更新。"
    ).gemma_code == "zh"
    assert detect_source_language(
        "大型預訓練語言模型可以在參數中存儲事實性知識，這是一個重要的研究問題。"
    ).gemma_code == "zh-TW"
    assert detect_source_language(
        "大規模言語モデルはパラメータ内に事実知識を保持することができる。"
    ).gemma_code == "ja"
    assert detect_source_language(
        "대규모 사전 학습 언어 모델은 매개변수에 사실적 지식을 저장합니다."
    ).gemma_code == "ko"
    assert detect_source_language(
        "Die großen Sprachmodelle können Faktenwissen speichern, aber nicht einfach aktualisieren."
    ).gemma_code == "de"
    assert detect_source_language(
        "Les grands modèles de langage peuvent mémoriser des connaissances dans leurs paramètres."
    ).gemma_code == "fr"
    assert detect_source_language(
        "Los modelos de lenguaje grandes pueden almacenar conocimiento en sus parámetros."
    ).gemma_code == "es"
    assert detect_source_language(
        "Большие языковые модели способны хранить фактические знания в параметрах."
    ).gemma_code == "ru"
    assert detect_source_language(
        "تستطيع نماذج اللغة الكبيرة تخزين المعرفة الواقعية داخل معاملاتها."
    ).gemma_code == "ar"


def test_simplified_and_traditional_chinese_do_not_short_circuit() -> None:
    zh_hans = resolve_language("Simplified Chinese")
    zh_hant = resolve_language("Traditional Chinese")
    assert is_same_language(zh_hans, zh_hant) is False
    assert is_same_language(zh_hans, resolve_language("zh-CN")) is True


def test_extractor_dehyphenates_and_normalizes_ligatures() -> None:
    assert (
        BlockExtractor.normalize_raw_text("e\ufb03cient \ufb01lter\u00ading")
        == "efficient filtering"
    )

    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((30, 50), "We evaluate modern pre-", fontsize=12)
    page.insert_text((30, 66), "trained trans-", fontsize=12)
    page.insert_text((30, 82), "formers on PDF layout.", fontsize=12)
    try:
        extractor = BlockExtractor()
        result = extractor.extract_from_page(page, (20.0, 35.0, 360.0, 100.0))
        assert result.mode == "native_text"
        assert result.text == "We evaluate modern pretrained transformers on PDF layout."
        assert result.detected_language == "en"
    finally:
        doc.close()


def test_extractor_preserves_bullet_list_breaks_and_cjk_lines() -> None:
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((30, 50), "- First contribution", fontsize=12)
    page.insert_text((30, 66), "- Second contribution", fontsize=12)
    try:
        extractor = BlockExtractor()
        result = extractor.extract_from_page(page, (20.0, 35.0, 360.0, 90.0))
        assert result.mode == "native_text"
        assert result.text == "- First contribution\n- Second contribution"
    finally:
        doc.close()


def test_extractor_flags_empty_scanned_region_and_runs_phase2_hook(
    tmp_path: Path,
) -> None:
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    try:
        extractor = BlockExtractor()
        empty = extractor.extract_from_page(page, (10.0, 10.0, 200.0, 100.0))
        assert empty.mode == "needs_fallback"
        assert empty.fallback_reason == "empty_text_layer"

        class DummyOcrFallback:
            def extract_from_crop(self, crop_path: Path, page_number: int, bbox):
                return "Recovered scanned text from Phase 2 hook."

        crop = tmp_path / "crop.png"
        crop.write_bytes(b"fake-png")
        with_hook = BlockExtractor(fallback_extractor=DummyOcrFallback())
        recovered = with_hook.resolve_fallback_if_available(
            empty, crop_path=crop, page_number=1, bbox=(10.0, 10.0, 200.0, 100.0)
        )
        assert recovered.mode == "fallback_text"
        assert recovered.text == "Recovered scanned text from Phase 2 hook."
    finally:
        doc.close()


def test_reflow_ocr_lines_joins_wrapped_prose_and_preserves_bullets() -> None:
    from app.services.ocr import reflow_ocr_lines

    raw = (
        "Designed and implemented in-page inter-\n"
        "actions: hovering over text displays translation\n"
        "• First bullet item\n"
        "• Second bullet item"
    )
    assert reflow_ocr_lines(raw) == (
        "Designed and implemented in-page interactions: hovering over text displays translation\n"
        "• First bullet item\n"
        "• Second bullet item"
    )


def test_scheduler_recovers_needs_fallback_block_via_ocr_on_hover(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    import asyncio
    import io
    from starlette.datastructures import UploadFile
    from app.config import Settings
    from app.services.documents import DocumentStore, StoredBlock
    from app.services.engine.base import EngineHealth, TranslationTaskInput
    from app.services.translation import TranslationService

    class FakeOcr:
        def __init__(self) -> None:
            self.calls = 0

        def extract_from_crop(self, crop_path: Path, page_number: int, bbox):
            self.calls += 1
            return "Vector outlined resume paragraph\nwith wrapped text."

    class EchoEngine:
        model_id = "fake-mt"
        is_configured = True

        async def ensure_ready(self) -> None:
            return None

        async def shutdown(self) -> None:
            return None

        async def health_check(self) -> EngineHealth:
            return EngineHealth(ok=True, model=self.model_id, message="OK")

        async def stream_translate(self, task: TranslationTaskInput, *, cancel_event=None):
            yield f"译:{task.text}"

    async def scenario() -> None:
        settings = Settings.from_env(
            {"BACKEND_DATA_DIR": str(tmp_path / "data"), "ENABLE_PAGE_PREFETCH": "false"}
        )
        store = DocumentStore(settings)
        ocr = FakeOcr()
        service = TranslationService(
            settings, store, engine=EchoEngine(), fallback_extractor=ocr
        )

        upload = UploadFile(filename="outlined.pdf", file=io.BytesIO(pdf_bytes))
        meta = await store.create_from_upload(upload)
        doc_dir = store.document_dir(meta.document_id)
        crop_name = "00000000-0000-4000-8000-000000000055.png"
        (doc_dir / crop_name).write_bytes(b"fake-png")

        block = StoredBlock(
            block_id="00000000-0000-4000-8000-000000000055",
            page=1,
            bbox=[10, 10, 200, 60],
            confidence=0.98,
            text="",
            extraction_mode="needs_fallback",
            fallback_reason="empty_text_layer",
            crop_filename=crop_name,
        )
        store.replace_blocks_for_pages(meta.document_id, [1], [block])

        res = await service.translate_blocks(
            meta.document_id, [block.block_id], target_language="Simplified Chinese"
        )
        assert res[0].text == "译:Vector outlined resume paragraph\nwith wrapped text."
        assert ocr.calls == 1

        persisted = store.get_blocks(meta.document_id, [block.block_id])[0]
        assert persisted.extraction_mode == "fallback_text"
        assert "Vector outlined resume paragraph" in persisted.text
        await service.shutdown()

    asyncio.run(scenario())
