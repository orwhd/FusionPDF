from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import fitz
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import ProviderConfig, TranslationItem
from app.services.layout import LayoutBlock
from app.services.translation import (
    ProviderCapabilities,
    ProviderTestResult,
)


class FakeLayoutService:
    def analyze(
        self,
        document_id: str,
        pdf_path: Path,
        page_numbers: Sequence[int],
        output_dir: Path,
    ) -> List[LayoutBlock]:
        blocks = []
        for page_number in page_numbers:
            blocks.append(
                LayoutBlock(
                    block_id=f"00000000-0000-4000-8000-{page_number:012d}",
                    page=page_number,
                    label="text",
                    bbox=(20.0, 30.0, 200.0, 80.0),
                    confidence=0.99,
                    text="FusionPDF test paragraph for local translation.",
                    extraction_mode="native_text",
                    detected_language="en",
                )
            )
        return blocks


class FakeTranslationService:
    is_configured = True

    async def translate_blocks(
        self,
        document_id: str,
        block_ids: List[str],
        target_language: str,
        source_language: str = "auto",
        provider_override: Optional[ProviderConfig] = None,
        is_disconnected=None,
    ) -> List[TranslationItem]:
        return [
            TranslationItem(block_id=block_id, text=f"{target_language}: translated")
            for block_id in block_ids
        ]

    async def test_provider(
        self, provider_override: Optional[ProviderConfig] = None
    ) -> ProviderTestResult:
        return ProviderTestResult(
            model="local-test-gguf",
            message="Local llama.cpp engine ready",
            capabilities=ProviderCapabilities(
                supports_reasoning=False,
                supports_reasoning_effort=False,
                reasoning_effort_values=(),
            ),
        )

    def invalidate_document(self, document_id: str) -> None:
        return None

    def invalidate_blocks(self, document_id: str, block_ids: List[str]) -> None:
        return None

    def on_pages_located(self, document_id: str, blocks) -> None:
        return None


@pytest.fixture
def pdf_bytes() -> bytes:
    document = fitz.open()
    page = document.new_page(width=300, height=300)
    page.insert_text((24, 48), "FusionPDF test paragraph")
    try:
        return document.tobytes()
    finally:
        document.close()


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
        }
    )
    app = create_app(
        settings=settings,
        layout_service=FakeLayoutService(),
        translation_service=FakeTranslationService(),
    )
    with TestClient(app) as test_client:
        yield test_client
