from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Request, UploadFile, status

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
from app.services.documents import StoredBlock


router = APIRouter()


def _services(request: Request) -> Services:
    return request.app.state.services


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    services = _services(request)
    return HealthResponse(
        version=services.documents.settings.app_version,
        translation_configured=services.documents.settings.provider_configured,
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
    metadata = services.documents.read_metadata(document_id)
    pages = list(dict.fromkeys(payload.pages))
    invalid_pages = [page for page in pages if page < 1 or page > metadata.page_count]
    if invalid_pages:
        raise ApiError(
            ErrorCode.INVALID_PAGE,
            "One or more page numbers are outside the PDF.",
            {"pages": invalid_pages, "page_count": metadata.page_count},
        )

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
            crop_filename=block.crop_filename,
        )
        for block in detected
    ]
    services.documents.replace_blocks_for_pages(document_id, pages, stored)
    services.translation.invalidate_document(document_id)

    return LayoutResponse(
        document_id=document_id,
        page_count=metadata.page_count,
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
    translations = await services.translation.translate_blocks(
        document_id=document_id,
        block_ids=payload.block_ids,
        target_language=payload.target_language,
        source_language=payload.source_language,
        provider_override=payload.provider,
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
