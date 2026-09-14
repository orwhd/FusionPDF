from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.main import create_app
from app.schemas import ProviderConfig
from app.services.layout import LayoutBlock


class _FakeLayoutService:
    def analyze(self, document_id, pdf_path, page_numbers, output_dir):
        crop = output_dir / "stream-block.png"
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


def _parse_sse(body: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}
    for line in body.splitlines():
        if line.startswith("event: "):
            current["event"] = line.removeprefix("event: ")
        elif line.startswith("data: "):
            current["data"] = json.loads(line.removeprefix("data: "))
        elif not line and current:
            events.append(current)
            current = {}
    if current:
        events.append(current)
    return events


def _prepare_document(client: TestClient, pdf_bytes: bytes) -> str:
    upload = client.post(
        "/api/v1/documents",
        files={"file": ("stream.pdf", pdf_bytes, "application/pdf")},
    )
    document_id = upload.json()["document_id"]
    client.post(
        f"/api/v1/documents/{document_id}/text-blocks",
        json={"pages": [1]},
    )
    return document_id


def test_sse_stream_writes_cache_only_after_done(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = app.state.services.translation

    async def fake_stream(provider, messages):
        yield "第一行\n"
        yield "• 第二行"

    translation_service._stream_provider = fake_stream
    provider = {
        "base_url": "https://example.com/v1",
        "api_key": "super-secret-key",
        "model": "stream-model",
    }
    payload = {
        "block_ids": ["00000000-0000-4000-8000-000000000001"],
        "target_language": "Simplified Chinese",
        "source_language": "auto",
        "provider": provider,
    }

    with TestClient(app) as client:
        document_id = _prepare_document(client, pdf_bytes)
        response = client.post(
            f"/api/v2/documents/{document_id}/translations/stream",
            json=payload,
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(response.text)
        assert [event["event"] for event in events] == [
            "start",
            "delta",
            "delta",
            "done",
        ]
        assert events[-1]["data"]["text"] == "第一行\n• 第二行"
        assert events[-1]["data"]["cached"] is False
        assert "super-secret-key" not in response.text

        async def fail_if_called(provider, messages):
            raise AssertionError("cached translation should not call the Provider")

        translation_service._perform_translation = fail_if_called
        cached = client.post(
            f"/api/v1/documents/{document_id}/translations",
            json=payload,
        )
        assert cached.status_code == 200
        assert cached.json()["translations"][0]["text"] == "第一行\n• 第二行"


def test_sse_error_does_not_cache_partial_output(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = app.state.services.translation

    async def failing_stream(provider, messages):
        yield "partial"
        raise ApiError(ErrorCode.PROVIDER_TIMEOUT, "The provider timed out.")

    translation_service._stream_provider = failing_stream
    provider = {
        "base_url": "https://example.com/v1",
        "api_key": "super-secret-key",
        "model": "stream-model",
    }
    payload = {
        "block_ids": ["00000000-0000-4000-8000-000000000001"],
        "target_language": "Simplified Chinese",
        "source_language": "auto",
        "provider": provider,
    }

    with TestClient(app) as client:
        document_id = _prepare_document(client, pdf_bytes)
        response = client.post(
            f"/api/v2/documents/{document_id}/translations/stream",
            json=payload,
        )

        events = _parse_sse(response.text)
        assert [event["event"] for event in events] == ["start", "delta", "error"]
        assert events[-1]["data"]["code"] == "provider_timeout"
        assert "super-secret-key" not in response.text
        assert translation_service._cache == {}


def test_stream_cancellation_closes_upstream_without_caching(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = app.state.services.translation

    with TestClient(app) as client:
        document_id = _prepare_document(client, pdf_bytes)

    async def scenario() -> None:
        cancelled = asyncio.Event()

        async def long_stream(provider, messages):
            try:
                yield "partial"
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        translation_service._stream_provider = long_stream
        prepared = translation_service.prepare_translation_stream(
            document_id=document_id,
            block_ids=["00000000-0000-4000-8000-000000000001"],
            target_language="Simplified Chinese",
            source_language="auto",
            provider_override=ProviderConfig(
                base_url="https://example.com/v1",
                api_key="secret",
                model="stream-model",
            ),
        )
        events = translation_service.stream_translations(prepared)
        assert (await events.__anext__())["type"] == "start"
        assert (await events.__anext__())["type"] == "delta"
        await events.aclose()
        await asyncio.wait_for(cancelled.wait(), timeout=1)
        assert translation_service._cache == {}

    asyncio.run(scenario())
