from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.schemas import ProviderConfig, TranslationItem
from app.services.context_builder import TranslationMode
from app.services.documents import DocumentStore, StoredBlock
from app.services.engine.base import TranslationEngine
from app.services.engine.llamacpp import LlamaCppEngine
from app.services.extractor import FallbackExtractor
from app.services.ocr import HybridOcrFallbackExtractor
from app.services.scheduler import PriorityTranslationScheduler


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_reasoning: bool = False
    supports_reasoning_effort: bool = False
    reasoning_effort_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderTestResult:
    model: str
    message: str
    capabilities: ProviderCapabilities


@dataclass(frozen=True)
class PreparedTranslationStream:
    document_id: str
    blocks: List[StoredBlock]
    target_language: str
    source_language: str
    mode: TranslationMode = "paragraph"
    focus_word: str = ""


class TranslationService:
    """Local-first translation façade backed by PriorityTranslationScheduler and LlamaCppEngine."""

    def __init__(
        self,
        settings: Settings,
        store: DocumentStore,
        engine: Optional[TranslationEngine] = None,
        fallback_extractor: Optional[FallbackExtractor] = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.engine: TranslationEngine = engine or LlamaCppEngine(settings)
        self.scheduler = PriorityTranslationScheduler(
            engine=self.engine,
            store=store,
            enable_prefetch=settings.enable_page_prefetch,
            default_target_language=settings.default_target_language,
            fallback_extractor=fallback_extractor
            or HybridOcrFallbackExtractor(device=settings.layout_device),
        )

    @property
    def is_configured(self) -> bool:
        return self.engine.is_configured

    async def startup_warmup(self) -> None:
        if not self.engine.is_configured:
            return
        try:
            await self.engine.ensure_ready()
            warmup_fn = getattr(self.engine, "warmup_inference", None)
            if callable(warmup_fn):
                await warmup_fn(self.settings.default_target_language or "Simplified Chinese")
            ocr_warmup = getattr(self.scheduler.fallback_extractor, "warmup", None)
            if callable(ocr_warmup):
                await asyncio.to_thread(ocr_warmup)
        except Exception:
            # Startup warm-up is best-effort; on-demand requests surface actionable errors.
            return

    async def shutdown(self) -> None:
        await self.scheduler.shutdown()
        await self.engine.shutdown()

    def invalidate_document(self, document_id: str) -> None:
        self.scheduler.invalidate_document(document_id)

    def invalidate_blocks(
        self, document_id: str, block_ids: List[str]
    ) -> None:
        self.scheduler.invalidate_blocks(document_id, block_ids)

    def on_pages_located(
        self, document_id: str, blocks: List[StoredBlock]
    ) -> None:
        self.scheduler.notify_pages_located(document_id, blocks)

    async def ensure_blocks_ready_for_hover(
        self, document_id: str, blocks: List[StoredBlock]
    ) -> List[StoredBlock]:
        resolved: List[StoredBlock] = []
        for block in blocks:
            if not block.words and block.extraction_mode == "needs_fallback":
                block = await self.scheduler.ensure_block_ready_for_hover(
                    document_id, block
                )
            resolved.append(block)
        return resolved

    async def translate_blocks(
        self,
        document_id: str,
        block_ids: List[str],
        target_language: str,
        source_language: str = "auto",
        provider_override: Optional[ProviderConfig] = None,
        is_disconnected: Optional[Callable[[], object]] = None,
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
    ) -> List[TranslationItem]:
        blocks = self.store.get_blocks(document_id, block_ids)
        self.scheduler.record_session_target_language(document_id, target_language)

        results: List[TranslationItem] = []
        for block in blocks:
            text = await self.scheduler.translate_block_p0(
                document_id=document_id,
                block=block,
                target_language=target_language,
                source_language=source_language,
                mode=mode,
                focus_word=focus_word,
                is_disconnected=is_disconnected,
            )
            results.append(TranslationItem(block_id=block.block_id, text=text))

        # Schedule P1 background prefetch for remaining blocks on the hovered page(s).
        hovered_pages = {block.page for block in blocks}
        sibling_blocks = self.store.get_blocks_for_pages(document_id, hovered_pages)
        exclude_ids = (
            tuple(block.block_id for block in blocks) if mode == "paragraph" else ()
        )
        self.scheduler.enqueue_page_prefetch(
            document_id=document_id,
            blocks=sibling_blocks,
            target_language=target_language,
            exclude_block_ids=exclude_ids,
        )
        return results

    async def translate_web_text(
        self,
        *,
        text: str,
        target_language: str,
        source_language: str = "auto",
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
        page_url: str = "",
        page_title: str = "",
        article_summary: str = "",
        paragraph_text: str = "",
        prev_paragraph: str = "",
        next_paragraph: str = "",
        is_disconnected: Optional[Callable[[], object]] = None,
    ) -> str:
        return await self.scheduler.translate_web_p0(
            text=text,
            target_language=target_language,
            source_language=source_language,
            mode=mode,
            focus_word=focus_word,
            page_url=page_url,
            page_title=page_title,
            article_summary=article_summary,
            paragraph_text=paragraph_text,
            prev_paragraph=prev_paragraph,
            next_paragraph=next_paragraph,
            is_disconnected=is_disconnected,
        )

    def prepare_translation_stream(
        self,
        document_id: str,
        block_ids: List[str],
        target_language: str,
        source_language: str = "auto",
        provider_override: Optional[ProviderConfig] = None,
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
    ) -> PreparedTranslationStream:
        blocks = self.store.get_blocks(document_id, block_ids)
        self.scheduler.record_session_target_language(document_id, target_language)
        return PreparedTranslationStream(
            document_id=document_id,
            blocks=blocks,
            target_language=target_language,
            source_language=source_language,
            mode=mode,
            focus_word=focus_word,
        )

    async def stream_translations(
        self, prepared: PreparedTranslationStream
    ) -> AsyncIterator[Dict[str, Any]]:
        for block in prepared.blocks:
            yield {
                "type": "start",
                "block_id": block.block_id,
                "target_language": prepared.target_language,
                "mode": prepared.mode,
                "word": prepared.focus_word,
            }
            try:
                was_cached, delta_iter = await self.scheduler.stream_block_p0(
                    document_id=prepared.document_id,
                    block=block,
                    target_language=prepared.target_language,
                    source_language=prepared.source_language,
                    mode=prepared.mode,
                    focus_word=prepared.focus_word,
                )
                chunks: List[str] = []
                async for delta in delta_iter:
                    chunks.append(delta)
                    yield {
                        "type": "delta",
                        "block_id": block.block_id,
                        "text": delta,
                    }
                final_text = "".join(chunks).strip()
                yield {
                    "type": "done",
                    "block_id": block.block_id,
                    "text": final_text,
                    "cached": was_cached,
                }
            except asyncio.CancelledError:
                raise
            except ApiError as exc:
                yield {
                    "type": "error",
                    "block_id": block.block_id,
                    "code": exc.code.value,
                    "message": exc.message,
                }
            except Exception:
                yield {
                    "type": "error",
                    "block_id": block.block_id,
                    "code": ErrorCode.INTERNAL_ERROR.value,
                    "message": "An unexpected internal error occurred.",
                }

        hovered_pages = {block.page for block in prepared.blocks}
        sibling_blocks = self.store.get_blocks_for_pages(
            prepared.document_id, hovered_pages
        )
        self.scheduler.enqueue_page_prefetch(
            document_id=prepared.document_id,
            blocks=sibling_blocks,
            target_language=prepared.target_language,
            exclude_block_ids=tuple(b.block_id for b in prepared.blocks),
        )

    async def test_provider(
        self, provider_override: Optional[ProviderConfig] = None
    ) -> ProviderTestResult:
        health = await self.engine.health_check()
        return ProviderTestResult(
            model=health.model,
            message=health.message,
            capabilities=ProviderCapabilities(
                supports_reasoning=False,
                supports_reasoning_effort=False,
                reasoning_effort_values=(),
            ),
        )
