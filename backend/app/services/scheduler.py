from __future__ import annotations

import asyncio
import collections
import contextlib
import hashlib
import logging
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Deque, Dict, List, Literal, Optional, Set, Tuple

from app.errors import ApiError, ErrorCode
from app.services.context_builder import (
    ArticleContextBuilder,
    TranslationMode,
    build_web_article_context,
    extract_exact_sentence,
)
from app.services.documents import DocumentStore, StoredBlock, StoredWordBox
from app.services.engine.base import TranslationEngine, TranslationTaskInput
from app.services.extractor import (
    BlockExtractor,
    ExtractedWordBox,
    FallbackExtractor,
    synthesize_word_boxes_for_line,
)
from app.services.languages import (
    LanguageSpec,
    detect_source_language,
    is_same_language,
    resolve_language,
)


logger = logging.getLogger(__name__)

P0_HOVER = 0
P1_PREFETCH = 1


@dataclass(frozen=True)
class CacheKey:
    document_id: str
    block_id: str
    source_code: str
    target_code: str
    model_id: str
    mode: str = "paragraph"
    focus_word: str = ""


@dataclass(eq=False)
class _ScheduledJob:
    key: CacheKey
    document_id: str
    generation: int
    block: StoredBlock
    task_input: TranslationTaskInput
    priority: int
    future: asyncio.Future[str]
    waiters: int = 0
    abort_attempt: asyncio.Event = field(default_factory=asyncio.Event)
    preempted: bool = False
    delta_subscribers: List[asyncio.Queue[Optional[object]]] = field(
        default_factory=list
    )


class _EndOfStream:
    pass


_EOS = _EndOfStream()


class PriorityTranslationScheduler:
    """Multi-slot priority GPU scheduler: P0 hover preemption, disconnect abort, concurrent P1 page prefetch."""

    def __init__(
        self,
        engine: TranslationEngine,
        store: DocumentStore,
        *,
        enable_prefetch: bool = True,
        default_target_language: str = "",
        max_concurrency: Optional[int] = None,
        fallback_extractor: Optional[FallbackExtractor] = None,
    ) -> None:
        self.engine = engine
        self.store = store
        self.enable_prefetch = enable_prefetch
        self.default_target_language = default_target_language.strip()
        self.fallback_extractor = fallback_extractor
        self.context_builder = ArticleContextBuilder(store)
        self.max_concurrency = max(
            1,
            max_concurrency
            if max_concurrency is not None
            else int(getattr(engine, "parallel_slots", 1)),
        )

        self._cache: Dict[CacheKey, str] = {}
        self._document_generation: Dict[str, int] = {}
        self._session_target_language: Dict[str, str] = {}

        self._p0_queue: Deque[_ScheduledJob] = collections.deque()
        self._p1_queue: Deque[_ScheduledJob] = collections.deque()
        self._jobs_by_key: Dict[CacheKey, _ScheduledJob] = {}
        self._active_jobs: Set[_ScheduledJob] = set()
        self._work_event: Optional[asyncio.Event] = None
        self._worker_tasks: List[asyncio.Task[None]] = []
        self._closed = False

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def _ensure_worker(self) -> None:
        alive = [t for t in self._worker_tasks if not t.done()]
        self._worker_tasks = alive
        if not alive:
            self._closed = False
            self._work_event = asyncio.Event()
        while len(self._worker_tasks) < self.max_concurrency:
            self._worker_tasks.append(asyncio.create_task(self._worker_loop()))

    async def shutdown(self) -> None:
        self._closed = True
        for job in list(self._p0_queue) + list(self._p1_queue):
            if not job.future.done():
                job.future.cancel()
        self._p0_queue.clear()
        self._p1_queue.clear()
        self._jobs_by_key.clear()

        for active in list(self._active_jobs):
            active.abort_attempt.set()

        if self._worker_tasks:
            for task in self._worker_tasks:
                task.cancel()
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
            self._worker_tasks.clear()
        self._active_jobs.clear()
        self._work_event = None

    def invalidate_document(self, document_id: str) -> None:
        self.context_builder.invalidate_document(document_id)
        self._document_generation[document_id] = (
            self._document_generation.get(document_id, 0) + 1
        )
        self._session_target_language.pop(document_id, None)
        for key in [k for k in self._cache if k.document_id == document_id]:
            self._cache.pop(key, None)

        for queue in (self._p0_queue, self._p1_queue):
            kept: Deque[_ScheduledJob] = collections.deque()
            while queue:
                job = queue.popleft()
                if job.document_id == document_id:
                    self._jobs_by_key.pop(job.key, None)
                    if not job.future.done():
                        job.future.cancel()
                else:
                    kept.append(job)
            queue.extend(kept)

        for active in list(self._active_jobs):
            if active.document_id == document_id:
                active.abort_attempt.set()

    def invalidate_blocks(
        self, document_id: str, block_ids: List[str]
    ) -> None:
        if not block_ids:
            return
        removed_ids = set(block_ids)
        for key in [
            k
            for k in self._cache
            if k.document_id == document_id and k.block_id in removed_ids
        ]:
            self._cache.pop(key, None)

        for queue in (self._p0_queue, self._p1_queue):
            kept: Deque[_ScheduledJob] = collections.deque()
            while queue:
                job = queue.popleft()
                if (
                    job.document_id == document_id
                    and job.block.block_id in removed_ids
                ):
                    self._jobs_by_key.pop(job.key, None)
                    if not job.future.done():
                        job.future.cancel()
                else:
                    kept.append(job)
            queue.extend(kept)

        for active in list(self._active_jobs):
            if (
                active.document_id == document_id
                and active.block.block_id in removed_ids
            ):
                active.abort_attempt.set()

    def notify_pages_located(
        self, document_id: str, blocks: List[StoredBlock]
    ) -> None:
        if not self.enable_prefetch or not blocks:
            return
        target = (
            self._session_target_language.get(document_id)
            or self.default_target_language
        )
        if not target:
            return
        self.enqueue_page_prefetch(
            document_id=document_id,
            blocks=blocks,
            target_language=target,
        )

    def record_session_target_language(
        self, document_id: str, target_language: str
    ) -> None:
        normalized = target_language.strip()
        if not normalized:
            return
        previous = self._session_target_language.get(document_id)
        self._session_target_language[document_id] = normalized
        if previous and previous != normalized:
            self._clear_p1_for_document(document_id)

    def enqueue_page_prefetch(
        self,
        *,
        document_id: str,
        blocks: List[StoredBlock],
        target_language: str,
        exclude_block_ids: Tuple[str, ...] = (),
    ) -> int:
        if not self.enable_prefetch or not self.engine.is_configured:
            return 0

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return 0

        self._ensure_worker()
        excluded = set(exclude_block_ids)
        generation = self._document_generation.get(document_id, 0)
        enqueued = 0

        for block in blocks:
            if block.block_id in excluded:
                continue
            has_crop = bool(block.crop_filename)
            if (block.extraction_mode == "needs_fallback" or not block.text.strip()) and not (
                has_crop and self.fallback_extractor is not None
            ):
                continue

            if block.text.strip() and block.extraction_mode != "needs_fallback":
                src_spec, tgt_spec = self._resolve_pair(block, "auto", target_language)
                if is_same_language(src_spec, tgt_spec):
                    continue
                src_code = src_spec.gemma_code
            else:
                tgt_spec = resolve_language(target_language)
                src_spec = resolve_language(block.detected_language or "en")
                src_code = "ocr-pending"

            key = CacheKey(
                document_id=document_id,
                block_id=block.block_id,
                source_code=src_code,
                target_code=tgt_spec.gemma_code,
                model_id=self.engine.model_id,
                mode="paragraph",
                focus_word="",
            )
            if key in self._cache or key in self._jobs_by_key:
                continue

            crop_path = self.store.crop_path(document_id, block)
            p1_chunks = (
                min(3, self.max_concurrency)
                if len(block.text) >= 420 and self.max_concurrency > 1
                else 1
            )
            context_text = (
                self.context_builder.build_context(
                    document_id, block, mode="paragraph"
                )
                if block.text.strip() and block.extraction_mode != "needs_fallback"
                else ""
            )
            job = _ScheduledJob(
                key=key,
                document_id=document_id,
                generation=generation,
                block=block,
                task_input=TranslationTaskInput(
                    text=block.text,
                    source_language=src_spec,
                    target_language=tgt_spec,
                    crop_path=crop_path,
                    max_parallel_chunks=p1_chunks,
                    context_text=context_text,
                    mode="paragraph",
                    focus_word="",
                ),
                priority=P1_PREFETCH,
                future=loop.create_future(),
                waiters=0,
            )
            # Prevent "Future exception was never retrieved" on background prefetch failures.
            job.future.add_done_callback(lambda fut: fut.exception() if not fut.cancelled() else None)
            self._p1_queue.append(job)
            self._jobs_by_key[key] = job
            enqueued += 1

        if enqueued and self._work_event is not None:
            self._work_event.set()
        return enqueued

    async def ensure_block_ready_for_hover(
        self, document_id: str, block: StoredBlock
    ) -> StoredBlock:
        if block.extraction_mode != "needs_fallback" and block.text.strip():
            return block
        try:
            return await self._ensure_block_text(document_id, block)
        except ApiError:
            return block

    async def _ensure_block_text(
        self, document_id: str, block: StoredBlock
    ) -> StoredBlock:
        if block.extraction_mode != "needs_fallback" and block.text.strip():
            return block

        if self.fallback_extractor is not None and block.crop_filename:
            crop_path = self.store.crop_path(document_id, block)
            if crop_path is not None and crop_path.is_file():
                bbox = (
                    float(block.bbox[0]),
                    float(block.bbox[1]),
                    float(block.bbox[2]),
                    float(block.bbox[3]),
                )
                rich_extract = getattr(
                    self.fallback_extractor, "extract_words_and_text_from_crop", None
                )
                recovered_words: Tuple[ExtractedWordBox, ...] = ()
                if callable(rich_extract):
                    recovered, recovered_words = await asyncio.to_thread(
                        rich_extract,
                        crop_path,
                        block.page,
                        bbox,
                    )
                else:
                    recovered = await asyncio.to_thread(
                        self.fallback_extractor.extract_from_crop,
                        crop_path,
                        block.page,
                        bbox,
                    )
                if recovered and recovered.strip():
                    cleaned = BlockExtractor.normalize_raw_text(recovered)
                    if cleaned:
                        if not recovered_words:
                            recovered_words = tuple(
                                synthesize_word_boxes_for_line(
                                    cleaned, bbox, clip_bbox=bbox
                                )
                            )
                        stored_words = [
                            StoredWordBox(text=w.text, bbox=list(w.bbox))
                            for w in recovered_words
                        ]
                        lang = detect_source_language(cleaned).gemma_code
                        persisted = self.store.update_block_extracted_text(
                            document_id,
                            block.block_id,
                            cleaned,
                            lang,
                            words=stored_words,
                        )
                        if persisted is not None:
                            return persisted
                        return block.model_copy(
                            update={
                                "text": cleaned,
                                "extraction_mode": "fallback_text",
                                "detected_language": lang,
                                "fallback_reason": None,
                                "words": stored_words,
                            }
                        )

        raise ApiError(
            ErrorCode.PROVIDER_EMPTY_CONTENT,
            "This block has no extractable text content.",
        )

    async def translate_block_p0(
        self,
        *,
        document_id: str,
        block: StoredBlock,
        target_language: str,
        source_language: str = "auto",
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
        is_disconnected: Optional[Callable[[], AsyncIterator[bool] | object]] = None,
    ) -> str:
        normalized_word = focus_word.strip() if mode in ("word", "sentence") else ""
        if mode == "word" and not normalized_word:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "A target word is required for word translation mode.",
            )

        block = await self._ensure_block_text(document_id, block)

        src_spec, tgt_spec = self._resolve_pair(block, source_language, target_language)
        if mode == "word":
            target_source_text = normalized_word
        elif mode == "sentence":
            target_source_text = extract_exact_sentence(block.text, normalized_word)
        else:
            target_source_text = block.text
        if is_same_language(src_spec, tgt_spec):
            return target_source_text

        cache_focus = (
            hashlib.sha256(target_source_text.encode("utf-8")).hexdigest()[:16]
            if mode == "sentence"
            else normalized_word
        )
        key = CacheKey(
            document_id=document_id,
            block_id=block.block_id,
            source_code=src_spec.gemma_code,
            target_code=tgt_spec.gemma_code,
            model_id=self.engine.model_id,
            mode=mode,
            focus_word=cache_focus,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        context_text = self.context_builder.build_context(
            document_id,
            block,
            mode=mode,
            focus_word=normalized_word,
        )
        job = self._acquire_or_promote_p0_job(
            key=key,
            document_id=document_id,
            block=block,
            src_spec=src_spec,
            tgt_spec=tgt_spec,
            source_text=target_source_text,
            context_text=context_text,
            mode=mode,
            focus_word=normalized_word,
        )

        disconnect_task: Optional[asyncio.Task[None]] = None
        if is_disconnected is not None:
            disconnect_task = asyncio.create_task(
                self._poll_disconnect(is_disconnected)
            )

        shielded_future = asyncio.shield(job.future)
        try:
            if disconnect_task is None:
                return await shielded_future

            done, _ = await asyncio.wait(
                {shielded_future, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done and not job.future.done():
                shielded_future.cancel()
                raise asyncio.CancelledError("Client disconnected during translation")
            return await shielded_future
        except asyncio.CancelledError:
            shielded_future.cancel()
            self._release_p0_waiter(job)
            raise
        finally:
            if disconnect_task is not None:
                disconnect_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await disconnect_task

    async def translate_web_p0(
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
        is_disconnected: Optional[Callable[[], AsyncIterator[bool] | object]] = None,
    ) -> str:
        paragraph_source = BlockExtractor.normalize_raw_text(paragraph_text or text)
        sentence_source = (
            BlockExtractor.normalize_raw_text(text) if mode == "sentence" else ""
        )
        normalized_word = (
            (focus_word or text).strip()
            if mode == "word"
            else (focus_word or "").strip()
        )
        if mode == "word" and not normalized_word:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "A target word is required for word translation mode.",
            )
        if mode == "sentence" and not sentence_source:
            sentence_source = extract_exact_sentence(paragraph_source, normalized_word)
        if mode == "sentence" and not sentence_source:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "Translatable sentence text is required.",
            )
        if mode == "paragraph" and not paragraph_source:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "Translatable paragraph text is required.",
            )

        detect_basis = paragraph_source or sentence_source or normalized_word
        detected_lang = detect_source_language(detect_basis).gemma_code
        block_hash = hashlib.sha256(
            f"{page_url.strip()}\0{detect_basis}".encode("utf-8")
        ).hexdigest()[:24]
        synthetic_block = StoredBlock(
            block_id=block_hash,
            page=1,
            bbox=[0.0, 0.0, 0.0, 0.0],
            confidence=1.0,
            text=detect_basis,
            extraction_mode="native_text",
            detected_language=detected_lang,
            crop_filename=None,
        )

        src_spec, tgt_spec = self._resolve_pair(
            synthetic_block, source_language, target_language
        )
        if mode == "word":
            target_source_text = normalized_word
        elif mode == "sentence":
            target_source_text = sentence_source
        else:
            target_source_text = paragraph_source
        if is_same_language(src_spec, tgt_spec):
            return target_source_text

        cache_focus = (
            hashlib.sha256(target_source_text.encode("utf-8")).hexdigest()[:16]
            if mode == "sentence"
            else normalized_word
        )
        key = CacheKey(
            document_id="web",
            block_id=block_hash,
            source_code=src_spec.gemma_code,
            target_code=tgt_spec.gemma_code,
            model_id=self.engine.model_id,
            mode=mode,
            focus_word=cache_focus,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        context_text = build_web_article_context(
            page_title=page_title,
            article_summary=article_summary,
            paragraph_text=detect_basis,
            prev_paragraph=prev_paragraph,
            next_paragraph=next_paragraph,
            mode=mode,
            focus_word=normalized_word,
            target_sentence=target_source_text if mode == "sentence" else "",
        )
        job = self._acquire_or_promote_p0_job(
            key=key,
            document_id="web",
            block=synthetic_block,
            src_spec=src_spec,
            tgt_spec=tgt_spec,
            source_text=target_source_text,
            context_text=context_text,
            mode=mode,
            focus_word=normalized_word,
        )

        disconnect_task: Optional[asyncio.Task[None]] = None
        if is_disconnected is not None:
            disconnect_task = asyncio.create_task(
                self._poll_disconnect(is_disconnected)
            )

        shielded_future = asyncio.shield(job.future)
        try:
            if disconnect_task is None:
                return await shielded_future

            done, _ = await asyncio.wait(
                {shielded_future, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done and not job.future.done():
                shielded_future.cancel()
                raise asyncio.CancelledError("Client disconnected during web translation")
            return await shielded_future
        except asyncio.CancelledError:
            shielded_future.cancel()
            self._release_p0_waiter(job)
            raise
        finally:
            if disconnect_task is not None:
                disconnect_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await disconnect_task

    async def stream_block_p0(
        self,
        *,
        document_id: str,
        block: StoredBlock,
        target_language: str,
        source_language: str = "auto",
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
    ) -> Tuple[bool, AsyncIterator[str]]:
        normalized_word = focus_word.strip() if mode in ("word", "sentence") else ""
        if mode == "word" and not normalized_word:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "A target word is required for word translation mode.",
            )

        block = await self._ensure_block_text(document_id, block)

        src_spec, tgt_spec = self._resolve_pair(block, source_language, target_language)
        if mode == "word":
            target_source_text = normalized_word
        elif mode == "sentence":
            target_source_text = extract_exact_sentence(block.text, normalized_word)
        else:
            target_source_text = block.text
        if is_same_language(src_spec, tgt_spec):

            async def _passthrough() -> AsyncIterator[str]:
                yield target_source_text

            return True, _passthrough()

        cache_focus = (
            hashlib.sha256(target_source_text.encode("utf-8")).hexdigest()[:16]
            if mode == "sentence"
            else normalized_word
        )
        key = CacheKey(
            document_id=document_id,
            block_id=block.block_id,
            source_code=src_spec.gemma_code,
            target_code=tgt_spec.gemma_code,
            model_id=self.engine.model_id,
            mode=mode,
            focus_word=cache_focus,
        )
        cached = self._cache.get(key)
        if cached is not None:

            async def _cached_iter() -> AsyncIterator[str]:
                yield cached

            return True, _cached_iter()

        context_text = self.context_builder.build_context(
            document_id,
            block,
            mode=mode,
            focus_word=normalized_word,
        )
        delta_queue: asyncio.Queue[Optional[object]] = asyncio.Queue()
        job = self._acquire_or_promote_p0_job(
            key=key,
            document_id=document_id,
            block=block,
            src_spec=src_spec,
            tgt_spec=tgt_spec,
            source_text=target_source_text,
            context_text=context_text,
            mode=mode,
            focus_word=normalized_word,
            delta_queue=delta_queue,
        )

        async def _live_iter() -> AsyncIterator[str]:
            completed_normally = False
            try:
                while True:
                    item = await delta_queue.get()
                    if item is _EOS:
                        completed_normally = True
                        break
                    if isinstance(item, BaseException):
                        completed_normally = True
                        raise item
                    if isinstance(item, str) and item:
                        yield item
            finally:
                if delta_queue in job.delta_subscribers:
                    job.delta_subscribers.remove(delta_queue)
                if not completed_normally and not job.future.done():
                    self._release_p0_waiter(job)

        return False, _live_iter()

    def _acquire_or_promote_p0_job(
        self,
        *,
        key: CacheKey,
        document_id: str,
        block: StoredBlock,
        src_spec: LanguageSpec,
        tgt_spec: LanguageSpec,
        source_text: Optional[str] = None,
        context_text: str = "",
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
        delta_queue: Optional[asyncio.Queue[Optional[object]]] = None,
    ) -> _ScheduledJob:
        loop = asyncio.get_running_loop()
        self._ensure_worker()

        existing = self._jobs_by_key.get(key)
        if (
            existing is not None
            and not existing.abort_attempt.is_set()
            and not existing.future.done()
        ):
            existing.waiters += 1
            if delta_queue is not None:
                existing.delta_subscribers.append(delta_queue)
            if existing.priority == P1_PREFETCH:
                existing.priority = P0_HOVER
                existing.preempted = False
                existing.task_input = TranslationTaskInput(
                    text=existing.task_input.text,
                    source_language=existing.task_input.source_language,
                    target_language=existing.task_input.target_language,
                    crop_path=existing.task_input.crop_path,
                    max_parallel_chunks=(
                        1
                        if existing.task_input.mode in ("word", "sentence")
                        else self.max_concurrency
                    ),
                    context_text=existing.task_input.context_text or context_text,
                    mode=existing.task_input.mode,
                    focus_word=existing.task_input.focus_word,
                )
                if existing in self._p1_queue:
                    self._p1_queue.remove(existing)
                    self._p0_queue.append(existing)
                self._maybe_preempt_active_p1()
            if self._work_event is not None:
                self._work_event.set()
            return existing

        if existing is not None:
            self._jobs_by_key.pop(key, None)

        crop_path = (
            None
            if (mode in ("word", "sentence") or not block.crop_filename)
            else self.store.crop_path(document_id, block)
        )
        generation = self._document_generation.get(document_id, 0)
        effective_text = block.text if source_text is None else source_text
        job = _ScheduledJob(
            key=key,
            document_id=document_id,
            generation=generation,
            block=block,
            task_input=TranslationTaskInput(
                text=effective_text,
                source_language=src_spec,
                target_language=tgt_spec,
                crop_path=crop_path,
                max_parallel_chunks=(
                    1 if mode in ("word", "sentence") else self.max_concurrency
                ),
                context_text=context_text,
                mode=mode,
                focus_word=focus_word,
            ),
            priority=P0_HOVER,
            future=loop.create_future(),
            waiters=1,
        )
        if delta_queue is not None:
            job.delta_subscribers.append(delta_queue)
        self._p0_queue.append(job)
        self._jobs_by_key[key] = job
        self._maybe_preempt_active_p1()
        if self._work_event is not None:
            self._work_event.set()
        return job

    def _maybe_preempt_active_p1(self) -> None:
        for active in list(self._active_jobs):
            if active.priority == P1_PREFETCH and active.waiters == 0:
                active.preempted = True
                active.abort_attempt.set()

    def _release_p0_waiter(self, job: _ScheduledJob) -> None:
        job.waiters = max(0, job.waiters - 1)
        if job.waiters > 0:
            return

        if self._jobs_by_key.get(job.key) is job:
            self._jobs_by_key.pop(job.key, None)

        if job in self._p0_queue:
            self._p0_queue.remove(job)
            if not job.future.done():
                job.future.cancel()
        elif job in self._active_jobs:
            job.abort_attempt.set()

    def _clear_p1_for_document(self, document_id: str) -> None:
        kept: Deque[_ScheduledJob] = collections.deque()
        while self._p1_queue:
            job = self._p1_queue.popleft()
            if job.document_id == document_id:
                self._jobs_by_key.pop(job.key, None)
                if not job.future.done():
                    job.future.cancel()
            else:
                kept.append(job)
        self._p1_queue.extend(kept)

        for active in list(self._active_jobs):
            if (
                active.document_id == document_id
                and active.priority == P1_PREFETCH
                and active.waiters == 0
            ):
                active.abort_attempt.set()

    @staticmethod
    def _resolve_pair(
        block: StoredBlock, source_language: str, target_language: str
    ) -> Tuple[LanguageSpec, LanguageSpec]:
        tgt_spec = resolve_language(target_language)
        cleaned_src = source_language.strip()
        if not cleaned_src or cleaned_src.lower() == "auto":
            src_spec = detect_source_language(
                block.text, fallback=block.detected_language or "en"
            )
        else:
            src_spec = resolve_language(cleaned_src)
        return src_spec, tgt_spec

    @staticmethod
    async def _poll_disconnect(is_disconnected: Callable[[], object]) -> None:
        while True:
            await asyncio.sleep(0.05)
            result = is_disconnected()
            disconnected = (
                await result if asyncio.iscoroutine(result) else bool(result)
            )
            if disconnected:
                return

    async def _worker_loop(self) -> None:
        while not self._closed:
            job = self._pop_next_job()
            if job is None:
                if self._work_event is not None:
                    if not self._has_runnable_work():
                        self._work_event.clear()
                    if not self._has_runnable_work():
                        await self._work_event.wait()
                continue

            self._active_jobs.add(job)
            chunks: List[str] = []
            try:
                if (
                    job.block.extraction_mode == "needs_fallback"
                    or not job.task_input.text.strip()
                ):
                    recovered_block = await self._ensure_block_text(
                        job.document_id, job.block
                    )
                    job.block = recovered_block
                    src_spec = detect_source_language(
                        recovered_block.text,
                        fallback=recovered_block.detected_language or "en",
                    )
                    tgt_spec = job.task_input.target_language
                    resolved_mode = job.task_input.mode
                    resolved_word = job.task_input.focus_word
                    resolved_key = CacheKey(
                        document_id=job.document_id,
                        block_id=recovered_block.block_id,
                        source_code=src_spec.gemma_code,
                        target_code=tgt_spec.gemma_code,
                        model_id=self.engine.model_id,
                        mode=resolved_mode,
                        focus_word=resolved_word,
                    )
                    effective_source = (
                        resolved_word if resolved_mode == "word" else recovered_block.text
                    )
                    if is_same_language(src_spec, tgt_spec):
                        final_same = effective_source
                        if (
                            self._document_generation.get(job.document_id, 0)
                            == job.generation
                        ):
                            self._cache[resolved_key] = final_same
                        if self._jobs_by_key.get(job.key) is job:
                            self._jobs_by_key.pop(job.key, None)
                        if not job.future.done():
                            job.future.set_result(final_same)
                        for subscriber in list(job.delta_subscribers):
                            subscriber.put_nowait(final_same)
                            subscriber.put_nowait(_EOS)
                        continue
                    recovered_ctx = self.context_builder.build_context(
                        job.document_id,
                        recovered_block,
                        mode=resolved_mode,
                        focus_word=resolved_word,
                    )
                    job.task_input = TranslationTaskInput(
                        text=effective_source,
                        source_language=src_spec,
                        target_language=tgt_spec,
                        crop_path=job.task_input.crop_path,
                        max_parallel_chunks=job.task_input.max_parallel_chunks,
                        context_text=recovered_ctx,
                        mode=resolved_mode,
                        focus_word=resolved_word,
                    )
                    if self._jobs_by_key.get(job.key) is job:
                        self._jobs_by_key.pop(job.key, None)
                    job.key = resolved_key
                    self._jobs_by_key[resolved_key] = job

                async for delta in self.engine.stream_translate(
                    job.task_input, cancel_event=job.abort_attempt
                ):
                    chunks.append(delta)
                    for subscriber in list(job.delta_subscribers):
                        subscriber.put_nowait(delta)

                if job.abort_attempt.is_set():
                    raise asyncio.CancelledError()

                final_text = "".join(chunks).strip()
                if not final_text:
                    raise ApiError(
                        ErrorCode.PROVIDER_EMPTY_CONTENT,
                        "Local translation model returned empty content.",
                    )

                if (
                    self._document_generation.get(job.document_id, 0)
                    == job.generation
                ):
                    self._cache[job.key] = final_text
                    if job.document_id == "web":
                        web_keys = [k for k in self._cache if k.document_id == "web"]
                        if len(web_keys) > 1024:
                            for stale_key in web_keys[: len(web_keys) - 1024]:
                                self._cache.pop(stale_key, None)

                if self._jobs_by_key.get(job.key) is job:
                    self._jobs_by_key.pop(job.key, None)
                if not job.future.done():
                    job.future.set_result(final_text)
                for subscriber in list(job.delta_subscribers):
                    subscriber.put_nowait(_EOS)

            except asyncio.CancelledError:
                current = asyncio.current_task()
                if self._closed or (
                    current is not None and current.cancelling() > 0
                ):
                    raise
                if (
                    job.preempted
                    and job.priority == P1_PREFETCH
                    and self._document_generation.get(job.document_id, 0)
                    == job.generation
                ):
                    job.preempted = False
                    job.abort_attempt = asyncio.Event()
                    self._p1_queue.appendleft(job)
                    self._jobs_by_key.setdefault(job.key, job)
                else:
                    if self._jobs_by_key.get(job.key) is job:
                        self._jobs_by_key.pop(job.key, None)
                    if not job.future.done():
                        job.future.cancel()
                    for subscriber in list(job.delta_subscribers):
                        subscriber.put_nowait(_EOS)

            except Exception as exc:
                wrapped: BaseException = (
                    exc
                    if isinstance(exc, ApiError)
                    else ApiError(
                        ErrorCode.INTERNAL_ERROR,
                        "An unexpected local translation error occurred.",
                    )
                )
                if self._jobs_by_key.get(job.key) is job:
                    self._jobs_by_key.pop(job.key, None)
                if not job.future.done():
                    job.future.set_exception(wrapped)
                for subscriber in list(job.delta_subscribers):
                    subscriber.put_nowait(wrapped)
            finally:
                self._active_jobs.discard(job)
                if self._work_event is not None and self._has_runnable_work():
                    self._work_event.set()

    def _has_active_p0(self) -> bool:
        return any(j.priority == P0_HOVER for j in self._active_jobs)

    def _has_runnable_work(self) -> bool:
        if self._p0_queue:
            return True
        if self._p1_queue and not self._has_active_p0():
            return True
        return False

    def _pop_next_job(self) -> Optional[_ScheduledJob]:
        while self._p0_queue:
            job = self._p0_queue.popleft()
            if not job.future.cancelled():
                return job
            self._jobs_by_key.pop(job.key, None)

        # Keep all GPU continuous-batching slots dedicated to active P0 hover chunks;
        # launch P1 prefetch across all worker slots as soon as no P0 job is running.
        if self._has_active_p0():
            return None

        while self._p1_queue:
            job = self._p1_queue.popleft()
            if not job.future.cancelled():
                return job
            self._jobs_by_key.pop(job.key, None)

        return None
