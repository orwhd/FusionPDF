from __future__ import annotations

import asyncio
import io
from pathlib import Path

import fitz
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from app.config import Settings
from app.main import create_app
from app.schemas import ProviderConfig
from app.services.documents import DocumentStore, StoredBlock
from app.services.layout import LayoutBlock
from app.services.translation import TranslationService


def _create_document(store: DocumentStore, pdf_bytes: bytes) -> str:
    upload = UploadFile(filename="paper.pdf", file=io.BytesIO(pdf_bytes))
    metadata = asyncio.run(store.create_from_upload(upload))
    document_dir = store.document_dir(metadata.document_id)
    crop_filename = "block.png"
    (document_dir / crop_filename).write_bytes(b"png")
    store.replace_blocks_for_pages(
        metadata.document_id,
        [1],
        [
            StoredBlock(
                block_id="00000000-0000-4000-8000-000000000001",
                page=1,
                label="text",
                bbox=[20, 30, 200, 80],
                confidence=0.99,
                crop_filename=crop_filename,
            )
        ],
    )
    return metadata.document_id


def test_translation_prompt_and_response_preserve_line_breaks() -> None:
    messages = TranslationService._translation_messages(
        "image-data", "Simplified Chinese", "English"
    )
    system_prompt = messages[0]["content"].lower()

    assert "line breaks" in system_prompt
    assert "paragraph separation" in system_prompt
    assert "bullet/list structure" in system_prompt
    assert "newline characters" in system_prompt

    content = TranslationService._extract_content(
        {
            "choices": [
                {
                    "message": {
                        "content": "第一行\n• 第二条\n\n第二段"
                    }
                }
            ]
        }
    )
    assert content == "第一行\n• 第二条\n\n第二段"


def test_translation_cache_deduplicates_and_invalidates(tmp_path: Path, pdf_bytes: bytes) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    store = DocumentStore(settings)
    document_id = _create_document(store, pdf_bytes)
    service = TranslationService(settings, store)
    calls = 0

    async def fake_perform_translation(provider, messages):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return f"translation-{calls}"

    service._perform_translation = fake_perform_translation
    first_provider = ProviderConfig(
        base_url="https://example.com/v1",
        api_key="first-secret",
        model="vision-model",
    )
    same_provider_different_key = ProviderConfig(
        base_url="https://example.com/v1",
        api_key="second-secret",
        model="vision-model",
    )

    async def scenario():
        first, second = await asyncio.gather(
            service.translate_blocks(
                document_id,
                ["00000000-0000-4000-8000-000000000001"],
                "Simplified Chinese",
                "auto",
                first_provider,
            ),
            service.translate_blocks(
                document_id,
                ["00000000-0000-4000-8000-000000000001"],
                "Simplified Chinese",
                "auto",
                same_provider_different_key,
            ),
        )
        assert first[0].text == second[0].text
        assert calls == 1

        cached = await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Simplified Chinese",
            "auto",
            same_provider_different_key,
        )
        assert cached[0].text == first[0].text
        assert calls == 1

        await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Japanese",
            "auto",
            first_provider,
        )
        assert calls == 2

        await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Japanese",
            "auto",
            ProviderConfig(
                base_url="https://example.com/v1",
                api_key="first-secret",
                model="another-model",
            ),
        )
        assert calls == 3

        service.invalidate_document(document_id)
        await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Simplified Chinese",
            "auto",
            first_provider,
        )
        assert calls == 4
        assert all("secret" not in repr(key) for key in service._cache)

    asyncio.run(scenario())


class _FakeLayoutService:
    def analyze(self, document_id, pdf_path, page_numbers, output_dir):
        crop = output_dir / "cached-block.png"
        crop.write_bytes(b"png")
        return [
            LayoutBlock(
                block_id="00000000-0000-4000-8000-000000000001",
                page=1,
                label="text",
                bbox=(20, 30, 200, 80),
                confidence=0.99,
                crop_filename=crop.name,
            )
        ]


def test_relayout_invalidates_document_cache(tmp_path: Path, pdf_bytes: bytes) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = app.state.services.translation
    calls = 0

    async def fake_perform_translation(provider, messages):
        nonlocal calls
        calls += 1
        return f"translation-{calls}"

    translation_service._perform_translation = fake_perform_translation
    provider = {
        "base_url": "https://example.com/v1",
        "api_key": "secret",
        "model": "vision-model",
    }

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/documents",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        document_id = upload.json()["document_id"]
        block_id = "00000000-0000-4000-8000-000000000001"
        payload = {
            "block_ids": [block_id],
            "target_language": "Simplified Chinese",
            "source_language": "auto",
            "provider": provider,
        }

        client.post(f"/api/v1/documents/{document_id}/text-blocks", json={"pages": [1]})
        client.post(f"/api/v1/documents/{document_id}/translations", json=payload)
        client.post(f"/api/v1/documents/{document_id}/translations", json=payload)
        assert calls == 1

        client.post(f"/api/v1/documents/{document_id}/text-blocks", json={"pages": [1]})
        client.post(f"/api/v1/documents/{document_id}/translations", json=payload)
        assert calls == 2
