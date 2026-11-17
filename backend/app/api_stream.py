from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.schemas import TranslationRequest
from app.services import Services


router = APIRouter()


def _services(request: Request) -> Services:
    return request.app.state.services


def _format_sse(event: Dict[str, Any]) -> str:
    return (
        f"event: {event['type']}\n"
        f"data: {json.dumps(event, ensure_ascii=False, separators=(',', ':'))}\n\n"
    )


@router.post(
    "/documents/{document_id}/translations/stream",
    include_in_schema=False,
    tags=["experimental"],
)
async def stream_translations(
    document_id: str, payload: TranslationRequest, request: Request
) -> StreamingResponse:
    services = _services(request)
    prepared = services.translation.prepare_translation_stream(
        document_id=document_id,
        block_ids=payload.block_ids,
        target_language=payload.target_language,
        source_language=payload.source_language,
        provider_override=payload.provider,
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in services.translation.stream_translations(prepared):
                if await request.is_disconnected():
                    break
                yield _format_sse(event)
        except Exception:
            yield _format_sse(
                {
                    "type": "error",
                    "block_id": None,
                    "code": "internal_error",
                    "message": "An unexpected internal error occurred.",
                }
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
