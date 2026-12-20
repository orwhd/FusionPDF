from __future__ import annotations

import asyncio
import inspect
import json
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.api import locate_and_store_blocks
from app.errors import ApiError, ErrorCode
from app.schemas import LayoutRequest, ProviderConfig, TranslationItem
from app.services import Services


router = APIRouter()


class WordHotzone(BaseModel):
    text: str
    bbox: Tuple[float, float, float, float]


class EnrichedTextBlock(BaseModel):
    block_id: str
    page: int
    label: Literal["text"] = "text"
    bbox: Tuple[float, float, float, float]
    confidence: float
    words: List[WordHotzone] = Field(default_factory=list)


class EnrichedLayoutResponse(BaseModel):
    document_id: str
    page_count: int
    blocks: List[EnrichedTextBlock]


class ContextualTranslationRequest(BaseModel):
    block_ids: List[str] = Field(min_length=1, max_length=50)
    target_language: str = Field(min_length=1, max_length=128)
    source_language: str = Field(default="auto", min_length=1, max_length=128)
    mode: Literal["paragraph", "sentence", "word"] = "paragraph"
    word: Optional[str] = Field(default=None, max_length=256)
    provider: Optional[ProviderConfig] = None


class ContextualTranslationResponse(BaseModel):
    document_id: str
    target_language: str
    mode: Literal["paragraph", "sentence", "word"] = "paragraph"
    word: Optional[str] = None
    translations: List[TranslationItem]


class WebTranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=16000)
    target_language: str = Field(min_length=1, max_length=128)
    source_language: str = Field(default="auto", min_length=1, max_length=128)
    mode: Literal["paragraph", "sentence", "word"] = "paragraph"
    word: Optional[str] = Field(default=None, max_length=256)
    page_url: str = Field(default="", max_length=2048)
    page_title: str = Field(default="", max_length=512)
    article_summary: str = Field(default="", max_length=2000)
    paragraph_text: str = Field(default="", max_length=16000)
    prev_paragraph: str = Field(default="", max_length=4000)
    next_paragraph: str = Field(default="", max_length=4000)


class WebTranslationResponse(BaseModel):
    target_language: str
    mode: Literal["paragraph", "sentence", "word"] = "paragraph"
    word: Optional[str] = None
    text: str


def _services(request: Request) -> Services:
    return request.app.state.services


def _format_sse(event: Dict[str, Any]) -> str:
    return (
        f"event: {event['type']}\n"
        f"data: {json.dumps(event, ensure_ascii=False, separators=(',', ':'))}\n\n"
    )


@router.post(
    "/documents/{document_id}/text-blocks",
    response_model=EnrichedLayoutResponse,
    include_in_schema=False,
    tags=["experimental"],
)
async def locate_enriched_text_blocks(
    document_id: str, payload: LayoutRequest, request: Request
) -> EnrichedLayoutResponse:
    services = _services(request)
    page_count, stored = await locate_and_store_blocks(
        services, document_id, payload.pages
    )
    ensure_words = getattr(
        services.translation, "ensure_blocks_ready_for_hover", None
    )
    if callable(ensure_words):
        stored = await ensure_words(document_id, stored)

    blocks = [
        EnrichedTextBlock(
            block_id=block.block_id,
            page=block.page,
            label="text",
            bbox=(
                float(block.bbox[0]),
                float(block.bbox[1]),
                float(block.bbox[2]),
                float(block.bbox[3]),
            ),
            confidence=block.confidence,
            words=[
                WordHotzone(
                    text=w.text,
                    bbox=(
                        float(w.bbox[0]),
                        float(w.bbox[1]),
                        float(w.bbox[2]),
                        float(w.bbox[3]),
                    ),
                )
                for w in block.words
            ],
        )
        for block in stored
    ]
    return EnrichedLayoutResponse(
        document_id=document_id,
        page_count=page_count,
        blocks=blocks,
    )


@router.post(
    "/documents/{document_id}/translations",
    response_model=ContextualTranslationResponse,
    include_in_schema=False,
    tags=["experimental"],
)
async def translate_contextual(
    document_id: str, payload: ContextualTranslationRequest, request: Request
) -> ContextualTranslationResponse | JSONResponse:
    cleaned_word = (payload.word or "").strip()
    if payload.mode == "word" and not cleaned_word:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Field 'word' is required when mode is 'word'.",
        )

    services = _services(request)
    translate_fn = services.translation.translate_blocks
    params = inspect.signature(translate_fn).parameters
    kwargs: Dict[str, Any] = {
        "document_id": document_id,
        "block_ids": payload.block_ids,
        "target_language": payload.target_language,
        "source_language": payload.source_language,
        "provider_override": payload.provider,
    }
    if "is_disconnected" in params:
        kwargs["is_disconnected"] = request.is_disconnected
    if "mode" in params:
        kwargs["mode"] = payload.mode
    if "focus_word" in params:
        kwargs["focus_word"] = cleaned_word

    try:
        translations = await translate_fn(**kwargs)
    except asyncio.CancelledError:
        return JSONResponse(
            status_code=499,
            content={
                "error": {
                    "code": "request_aborted",
                    "message": "The request was cancelled.",
                }
            },
        )
    return ContextualTranslationResponse(
        document_id=document_id,
        target_language=payload.target_language,
        mode=payload.mode,
        word=cleaned_word if payload.mode in ("word", "sentence") and cleaned_word else None,
        translations=translations,
    )


@router.post(
    "/web/translations",
    response_model=WebTranslationResponse,
    include_in_schema=False,
    tags=["experimental"],
)
async def translate_web_page_segment(
    payload: WebTranslationRequest, request: Request
) -> WebTranslationResponse | JSONResponse:
    cleaned_word = (payload.word or "").strip()
    if payload.mode == "word" and not cleaned_word:
        cleaned_word = payload.text.strip()
    if payload.mode == "word" and not cleaned_word:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Field 'word' is required when mode is 'word'.",
        )

    services = _services(request)
    translate_fn = getattr(services.translation, "translate_web_text", None)
    if not callable(translate_fn):
        raise ApiError(
            ErrorCode.INTERNAL_ERROR,
            "Web translation service is unavailable.",
        )

    try:
        translated = await translate_fn(
            text=payload.text,
            target_language=payload.target_language,
            source_language=payload.source_language,
            mode=payload.mode,
            focus_word=cleaned_word,
            page_url=payload.page_url,
            page_title=payload.page_title,
            article_summary=payload.article_summary,
            paragraph_text=payload.paragraph_text or payload.text,
            prev_paragraph=payload.prev_paragraph,
            next_paragraph=payload.next_paragraph,
            is_disconnected=request.is_disconnected,
        )
    except asyncio.CancelledError:
        return JSONResponse(
            status_code=499,
            content={
                "error": {
                    "code": "request_aborted",
                    "message": "The request was cancelled.",
                }
            },
        )
    return WebTranslationResponse(
        target_language=payload.target_language,
        mode=payload.mode,
        word=cleaned_word if payload.mode in ("word", "sentence") and cleaned_word else None,
        text=translated,
    )


@router.post(
    "/documents/{document_id}/translations/stream",
    include_in_schema=False,
    tags=["experimental"],
)
async def stream_translations(
    document_id: str, payload: ContextualTranslationRequest, request: Request
) -> StreamingResponse:
    cleaned_word = (payload.word or "").strip()
    if payload.mode == "word" and not cleaned_word:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Field 'word' is required when mode is 'word'.",
        )

    services = _services(request)
    prepare_fn = services.translation.prepare_translation_stream
    params = inspect.signature(prepare_fn).parameters
    kwargs: Dict[str, Any] = {
        "document_id": document_id,
        "block_ids": payload.block_ids,
        "target_language": payload.target_language,
        "source_language": payload.source_language,
        "provider_override": payload.provider,
    }
    if "mode" in params:
        kwargs["mode"] = payload.mode
    if "focus_word" in params:
        kwargs["focus_word"] = cleaned_word
    prepared = prepare_fn(**kwargs)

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
