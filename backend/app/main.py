from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import router as api_router
from app.api_stream import router as stream_router
from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services import Services
from app.services.cleanup import cleanup_loop
from app.services.documents import DocumentStore
from app.services.layout import PaddleLayoutService
from app.services.ocr import HybridOcrFallbackExtractor
from app.services.translation import TranslationService


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def _api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.payload())


async def _validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    details = [
        {
            "loc": list(error.get("loc", [])),
            "message": error.get("msg", "Invalid value."),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    error = ApiError(
        ErrorCode.INVALID_REQUEST,
        "The request payload is invalid.",
        details,
    )
    return JSONResponse(status_code=error.status_code, content=error.payload())


async def _unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled backend error")
    error = ApiError(ErrorCode.INTERNAL_ERROR, "An unexpected internal error occurred.")
    return JSONResponse(status_code=error.status_code, content=error.payload())


def create_app(
    settings: Optional[Settings] = None,
    layout_service: Optional[PaddleLayoutService] = None,
    translation_service: Optional[TranslationService] = None,
) -> FastAPI:
    app_settings = settings or Settings.from_env()
    documents = DocumentStore(app_settings)
    ocr_service: Optional[HybridOcrFallbackExtractor] = None
    if translation_service is None:
        ocr_service = HybridOcrFallbackExtractor(
            device=app_settings.layout_device,
            backend=app_settings.ocr_backend,
        )
        resolved_translation = TranslationService(
            app_settings, documents, fallback_extractor=ocr_service
        )
    else:
        resolved_translation = translation_service
        scheduler = getattr(resolved_translation, "scheduler", None)
        maybe_ocr = getattr(scheduler, "fallback_extractor", None)
        if isinstance(maybe_ocr, HybridOcrFallbackExtractor):
            ocr_service = maybe_ocr
    services = Services(
        documents=documents,
        layout=layout_service or PaddleLayoutService(app_settings),
        translation=resolved_translation,
        ocr=ocr_service,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop_event = asyncio.Event()
        cleanup_task = asyncio.create_task(
            cleanup_loop(
                documents,
                app_settings.cleanup_interval_seconds,
                stop_event,
                on_remove=services.translation.invalidate_document,
            )
        )
        warmup_task: Optional[asyncio.Task[None]] = None
        if hasattr(services.translation, "startup_warmup"):
            warmup_task = asyncio.create_task(services.translation.startup_warmup())
        try:
            yield
        finally:
            stop_event.set()
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                with suppress(asyncio.CancelledError):
                    await warmup_task
            if hasattr(services.translation, "shutdown"):
                await services.translation.shutdown()

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Local-first backend for PDF upload, text-block location, and offline paragraph translation.",
        lifespan=lifespan,
    )
    app.state.services = services
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(Exception, _unexpected_error_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.cors_origins),
        allow_origin_regex=app_settings.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.include_router(api_router, prefix="/api/v1")
    app.include_router(stream_router, prefix="/api/v2")

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "name": app_settings.app_name,
            "version": app_settings.app_version,
            "docs": "/docs",
        }

    return app


app = create_app()
