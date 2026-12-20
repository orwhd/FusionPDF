from __future__ import annotations

import asyncio
import inspect

from fastapi import APIRouter, File, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.errors import ApiError, ErrorCode
from app.schemas import (
    DocumentResponse,
    HealthResponse,
    LayoutRequest,
    LayoutResponse,
    ProviderTestRequest,
    ProviderTestResponse,
    TextBlock,
    TranslationRequest,
    TranslationResponse,
)
from app.services import Services
from app.services.documents import StoredBlock, StoredWordBox


router = APIRouter()


def _services(request: Request) -> Services:
    return request.app.state.services


async def locate_and_store_blocks(
    services: Services, document_id: str, pages_input: list[int]
) -> tuple[int, list[StoredBlock]]:
    metadata = services.documents.read_metadata(document_id)
    pages = list(dict.fromkeys(pages_input))
    invalid_pages = [page for page in pages if page < 1 or page > metadata.page_count]
    if invalid_pages:
        raise ApiError(
            ErrorCode.INVALID_PAGE,
            "One or more page numbers are outside the PDF.",
            {"pages": invalid_pages, "page_count": metadata.page_count},
        )

    previous_page_blocks = [
        block.block_id for block in metadata.blocks if block.page in set(pages)
    ]

    document_dir = services.documents.document_dir(document_id)
    detected = await asyncio.to_thread(
        services.layout.analyze,
        document_id,
        services.documents.source_pdf_path(document_id),
        pages,
        document_dir,
    )
    stored = [
        StoredBlock(
            block_id=block.block_id,
            page=block.page,
            label=block.label,
            bbox=list(block.bbox),
            confidence=block.confidence,
            text=getattr(block, "text", ""),
            extraction_mode=getattr(block, "extraction_mode", "native_text"),
            detected_language=getattr(block, "detected_language", "en"),
            fallback_reason=getattr(block, "fallback_reason", None),
            crop_filename=block.crop_filename,
            words=[
                StoredWordBox(text=w.text, bbox=list(w.bbox))
                for w in getattr(block, "words", ()) or ()
            ],
        )
        for block in detected
    ]
    services.documents.replace_blocks_for_pages(document_id, pages, stored)

    if hasattr(services.translation, "invalidate_blocks"):
        services.translation.invalidate_blocks(document_id, previous_page_blocks)
    else:
        services.translation.invalidate_document(document_id)

    if hasattr(services.translation, "on_pages_located"):
        services.translation.on_pages_located(document_id, stored)

    return metadata.page_count, stored


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    services = _services(request)
    configured = getattr(
        services.translation,
        "is_configured",
        services.documents.settings.translation_configured,
    )
    return HealthResponse(
        version=services.documents.settings.app_version,
        translation_configured=bool(configured),
    )


@router.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(
    request: Request, file: UploadFile = File(...)
) -> DocumentResponse:
    metadata = await _services(request).documents.create_from_upload(file)
    return DocumentResponse.model_validate(metadata.model_dump())


@router.post(
    "/documents/{document_id}/text-blocks",
    response_model=LayoutResponse,
    tags=["documents"],
)
async def locate_text_blocks(
    document_id: str, payload: LayoutRequest, request: Request
) -> LayoutResponse:
    services = _services(request)
    page_count, stored = await locate_and_store_blocks(
        services, document_id, payload.pages
    )
    return LayoutResponse(
        document_id=document_id,
        page_count=page_count,
        blocks=[TextBlock(**block.model_dump()) for block in stored],
    )


@router.post(
    "/documents/{document_id}/translations",
    response_model=TranslationResponse,
    tags=["translations"],
)
async def translate_blocks(
    document_id: str, payload: TranslationRequest, request: Request
) -> TranslationResponse:
    services = _services(request)
    translate_fn = services.translation.translate_blocks
    kwargs = {
        "document_id": document_id,
        "block_ids": payload.block_ids,
        "target_language": payload.target_language,
        "source_language": payload.source_language,
        "provider_override": payload.provider,
    }
    if "is_disconnected" in inspect.signature(translate_fn).parameters:
        kwargs["is_disconnected"] = request.is_disconnected

    try:
        translations = await translate_fn(**kwargs)
    except asyncio.CancelledError:
        # Return a normal JSONResponse instead of letting BaseException escape
        # CORSMiddleware as an un-headered HTTP 500 on reused keep-alive sockets.
        return JSONResponse(
            status_code=499,
            content={
                "error": {
                    "code": "request_aborted",
                    "message": "The request was cancelled.",
                }
            },
        )
    return TranslationResponse(
        document_id=document_id,
        target_language=payload.target_language,
        translations=translations,
    )


@router.post(
    "/providers/test",
    response_model=ProviderTestResponse,
    tags=["providers"],
)
async def test_provider(
    payload: ProviderTestRequest, request: Request
) -> ProviderTestResponse:
    services = _services(request)
    result = await services.translation.test_provider(payload.provider)
    return ProviderTestResponse(
        ok=True,
        model=result.model,
        message=result.message,
        supports_reasoning=result.capabilities.supports_reasoning,
        supports_reasoning_effort=result.capabilities.supports_reasoning_effort,
        reasoning_effort_values=list(
            result.capabilities.reasoning_effort_values
        ),
    )
