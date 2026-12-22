from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import ipaddress
import json
import socket
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx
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


class WebOcrCrop(BaseModel):
    x: float = Field(ge=0.0)
    y: float = Field(ge=0.0)
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)


class WebOcrRequest(BaseModel):
    image_base64: Optional[str] = Field(default=None, max_length=16_000_000)
    image_url: Optional[str] = Field(default=None, max_length=4096)
    crop: Optional[WebOcrCrop] = None


class WebOcrLine(BaseModel):
    text: str
    bbox: List[float]
    score: float


class WebOcrWord(BaseModel):
    text: str
    bbox: List[float]


class WebOcrResponse(BaseModel):
    engine: str
    image_width: int
    image_height: int
    text: str
    lines: List[WebOcrLine] = Field(default_factory=list)
    words: List[WebOcrWord] = Field(default_factory=list)


_MAX_OCR_IMAGE_BYTES = 10 * 1024 * 1024


def _decode_base64_image(raw: str) -> bytes:
    cleaned = raw.strip()
    if not cleaned:
        raise ApiError(ErrorCode.INVALID_REQUEST, "Field 'image_base64' is empty.")
    if cleaned.startswith("data:"):
        comma = cleaned.find(",")
        if comma == -1:
            raise ApiError(ErrorCode.INVALID_REQUEST, "Invalid data URL in 'image_base64'.")
        cleaned = cleaned[comma + 1 :].strip()
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Invalid base64 encoding in 'image_base64'.",
            str(exc),
        ) from exc
    if not decoded:
        raise ApiError(ErrorCode.INVALID_REQUEST, "Decoded image payload is empty.")
    if len(decoded) > _MAX_OCR_IMAGE_BYTES:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            f"Image payload exceeds maximum size of {_MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB.",
        )
    return decoded


def _is_disallowed_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


async def _validate_public_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Field 'image_url' must be a valid http:// or https:// URL.",
        )
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(str(ip_literal)):
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "Refusing to fetch image from non-public IP address.",
            )
        return url.strip()

    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            f"Failed to resolve image host '{host}'.",
            str(exc),
        ) from exc

    if not infos:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            f"Failed to resolve image host '{host}'.",
        )
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%", 1)[0]
        if _is_disallowed_ip(ip_str):
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "Refusing to fetch image resolving to a non-public IP address.",
            )
    return url.strip()


def _looks_like_image_bytes(data: bytes) -> bool:
    if data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff"):
        return True
    if data.startswith((b"GIF87a", b"GIF89a")):
        return True
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    return False


async def _fetch_public_image_url(url: str) -> bytes:
    current_url = await _validate_public_http_url(url)
    async with httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(10.0),
    ) as client:
        for _ in range(4):
            async with client.stream(
                "GET",
                current_url,
                headers={"User-Agent": "FusionPDF-OCR/0.2"},
            ) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location", "").strip()
                    if not location:
                        raise ApiError(
                            ErrorCode.INVALID_REQUEST,
                            "Image URL redirect missing Location header.",
                        )
                    current_url = await _validate_public_http_url(
                        urljoin(current_url, location)
                    )
                    continue

                if response.status_code >= 400:
                    raise ApiError(
                        ErrorCode.INVALID_REQUEST,
                        f"Failed to fetch image URL (HTTP {response.status_code}).",
                    )

                content_type = (
                    response.headers.get("content-type", "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                chunks: List[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > _MAX_OCR_IMAGE_BYTES:
                        raise ApiError(
                            ErrorCode.INVALID_REQUEST,
                            f"Remote image exceeds maximum size of {_MAX_OCR_IMAGE_BYTES // (1024 * 1024)} MB.",
                        )
                    chunks.append(chunk)
                data = b"".join(chunks)
                if not data:
                    raise ApiError(
                        ErrorCode.INVALID_REQUEST, "Remote image response is empty."
                    )
                if content_type and not content_type.startswith("image/"):
                    if not _looks_like_image_bytes(data):
                        raise ApiError(
                            ErrorCode.INVALID_REQUEST,
                            f"URL did not return an image (content-type: {content_type}).",
                        )
                return data
    raise ApiError(
        ErrorCode.INVALID_REQUEST, "Too many redirects while fetching image URL."
    )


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
    "/web/ocr",
    response_model=WebOcrResponse,
    include_in_schema=False,
    tags=["experimental"],
)
async def ocr_web_image(
    payload: WebOcrRequest, request: Request
) -> WebOcrResponse:
    if payload.image_base64:
        image_bytes = _decode_base64_image(payload.image_base64)
    elif payload.image_url:
        image_bytes = await _fetch_public_image_url(payload.image_url)
    else:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Provide either 'image_base64' or 'image_url'.",
        )

    services = _services(request)
    ocr_service = services.ocr
    if ocr_service is None:
        scheduler = getattr(services.translation, "scheduler", None)
        ocr_service = getattr(scheduler, "fallback_extractor", None)
    if ocr_service is None or not hasattr(ocr_service, "extract_from_image_bytes"):
        raise ApiError(
            ErrorCode.LAYOUT_MODEL_UNAVAILABLE,
            "Local OCR service is unavailable.",
        )

    crop_tuple = (
        (payload.crop.x, payload.crop.y, payload.crop.width, payload.crop.height)
        if payload.crop is not None
        else None
    )
    result = await asyncio.to_thread(
        ocr_service.extract_from_image_bytes,
        image_bytes,
        crop=crop_tuple,
    )
    return WebOcrResponse(
        engine=result.engine,
        image_width=result.image_width,
        image_height=result.image_height,
        text=result.text,
        lines=[
            WebOcrLine(
                text=ln.text,
                bbox=[round(v, 2) for v in ln.bbox],
                score=round(ln.score, 4),
            )
            for ln in result.lines
        ],
        words=[
            WebOcrWord(
                text=w.text,
                bbox=[round(v, 2) for v in w.bbox],
            )
            for w in result.words
        ],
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
