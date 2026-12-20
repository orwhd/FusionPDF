from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.main import create_app
from app.services.engine.base import EngineHealth, TranslationTaskInput
from app.services.layout import LayoutBlock
from app.services.translation import TranslationService


class _FakeLayoutService:
    def analyze(self, document_id, pdf_path, page_numbers, output_dir):
        return [
            LayoutBlock(
                block_id="00000000-0000-4000-8000-000000000001",
                page=1,
                label="text",
                bbox=(20, 30, 200, 80),
                confidence=0.99,
                text="First line\n- Second item",
                extraction_mode="native_text",
                detected_language="en",
            )
        ]


class _StreamableEngine:
    def __init__(self, stream_fn) -> None:
        self._stream_fn = stream_fn
        self.calls = 0

    @property
    def model_id(self) -> str:
        return "local-stream-gguf"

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
        self.calls += 1
        async for chunk in self._stream_fn(task, cancel_event):
            yield chunk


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
    async def fake_stream(task, cancel_event):
        yield "第一行\n"
        yield "• 第二行"

    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "ENABLE_PAGE_PREFETCH": "false",
        }
    )
    engine = _StreamableEngine(fake_stream)
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    app.state.services.translation = TranslationService(
        settings, app.state.services.documents, engine=engine
    )

    payload = {
        "block_ids": ["00000000-0000-4000-8000-000000000001"],
        "target_language": "Simplified Chinese",
        "source_language": "auto",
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
        assert engine.calls == 1

        cached = client.post(
            f"/api/v1/documents/{document_id}/translations",
            json=payload,
        )
        assert cached.status_code == 200
        assert cached.json()["translations"][0]["text"] == "第一行\n• 第二行"
        assert engine.calls == 1


def test_sse_error_does_not_cache_partial_output(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    async def failing_stream(task, cancel_event):
        yield "partial"
        raise ApiError(ErrorCode.PROVIDER_TIMEOUT, "Local model timed out.")

    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "ENABLE_PAGE_PREFETCH": "false",
        }
    )
    engine = _StreamableEngine(failing_stream)
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = TranslationService(
        settings, app.state.services.documents, engine=engine
    )
    app.state.services.translation = translation_service

    payload = {
        "block_ids": ["00000000-0000-4000-8000-000000000001"],
        "target_language": "Simplified Chinese",
        "source_language": "auto",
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
        assert translation_service.scheduler.cache_size == 0


def test_stream_cancellation_aborts_local_engine_without_caching(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    cancelled = asyncio.Event()

    async def long_stream(task, cancel_event):
        try:
            yield "partial"
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError()
                await asyncio.sleep(0.02)
        finally:
            cancelled.set()

    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "ENABLE_PAGE_PREFETCH": "false",
        }
    )
    engine = _StreamableEngine(long_stream)
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = TranslationService(
        settings, app.state.services.documents, engine=engine
    )
    app.state.services.translation = translation_service

    with TestClient(app) as client:
        document_id = _prepare_document(client, pdf_bytes)

    async def scenario() -> None:
        prepared = translation_service.prepare_translation_stream(
            document_id=document_id,
            block_ids=["00000000-0000-4000-8000-000000000001"],
            target_language="Simplified Chinese",
            source_language="auto",
        )
        events = translation_service.stream_translations(prepared)
        assert (await events.__anext__())["type"] == "start"
        assert (await events.__anext__())["type"] == "delta"
        await events.aclose()
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)
        assert translation_service.scheduler.cache_size == 0
        await translation_service.shutdown()

    asyncio.run(scenario())
