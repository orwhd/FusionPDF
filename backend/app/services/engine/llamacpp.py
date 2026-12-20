from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import subprocess
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services.chunker import (
     _prose_joiner_for_pair,
    build_parallel_chunk_plan,
)
from app.services.engine.base import EngineHealth, TranslationTaskInput


logger = logging.getLogger(__name__)


class LlamaCppEngine:
    """Managed local llama-server (GGUF) translation engine with instant stream abort."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._startup_lock = asyncio.Lock()
        self._server_verified_healthy = False
        self._http_client: Optional[httpx.AsyncClient] = None
        self._http_client_loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def model_id(self) -> str:
        return self.settings.local_model_id

    @property
    def parallel_slots(self) -> int:
        return max(1, self.settings.llama_parallel_slots)

    @property
    def is_configured(self) -> bool:
        return self.settings.translation_configured

    @property
    def base_url(self) -> str:
        if self.settings.llama_server_url:
            return self.settings.llama_server_url
        return f"http://{self.settings.llama_server_host}:{self.settings.llama_server_port}"

    async def ensure_ready(self) -> None:
        if not self.is_configured:
            missing_parts = []
            if not self.settings.llama_server_url:
                if not self.settings.llama_binary_resolved:
                    missing_parts.append(
                        f"llama-server binary ({self.settings.llama_server_bin!r}) not found"
                    )
                if not self.settings.local_model_path.is_file():
                    missing_parts.append(
                        f"GGUF model not found at {self.settings.local_model_path}"
                    )
            detail = "; ".join(missing_parts) or "Local model is not configured."
            raise ApiError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                f"Local translation engine is not ready ({detail}). Run backend/scripts/setup_local_model.py first.",
            )

        if self._server_verified_healthy and (
            self.settings.llama_server_url
            or (self._process is not None and self._process.poll() is None)
        ):
            return

        if await self._probe_server_health():
            self._server_verified_healthy = True
            return

        if self.settings.llama_server_url:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                f"Configured local llama-server at {self.settings.llama_server_url} is unreachable.",
            )

        async with self._startup_lock:
            if await self._probe_server_health():
                self._server_verified_healthy = True
                return
            await self._spawn_server()
            self._server_verified_healthy = True

    async def _get_http_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._http_client is not None
            and not self._http_client.is_closed
            and self._http_client_loop is loop
        ):
            return self._http_client

        if self._http_client is not None and not self._http_client.is_closed:
            with contextlib.suppress(Exception):
                await self._http_client.aclose()

        use_tls = self.base_url.lower().startswith("https://")
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=5.0,
                read=self.settings.translation_timeout_seconds,
                write=10.0,
                pool=10.0,
            ),
            limits=httpx.Limits(
                max_keepalive_connections=16,
                max_connections=32,
                keepalive_expiry=300.0,
            ),
            verify=use_tls,
        )
        self._http_client_loop = loop
        return self._http_client

    async def shutdown(self) -> None:
        self._server_verified_healthy = False
        if self._http_client is not None and not self._http_client.is_closed:
            client = self._http_client
            self._http_client = None
            self._http_client_loop = None
            with contextlib.suppress(Exception):
                await client.aclose()
        proc = self._process
        self._process = None
        if proc is None or proc.poll() is not None:
            return

        logger.info("Stopping managed llama-server (pid=%s)", proc.pid)
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            return
        except Exception:
            proc.terminate()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            await asyncio.sleep(0.1)

        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        with contextlib.suppress(Exception):
            await asyncio.to_thread(proc.wait, 2.0)

    async def health_check(self) -> EngineHealth:
        self._server_verified_healthy = False
        await self.ensure_ready()
        return EngineHealth(
            ok=True,
            model=self.model_id,
            message="Local llama.cpp engine ready",
        )

    async def warmup_inference(self, target_language: str = "Simplified Chinese") -> None:
        """Compile Metal compute pipelines and prime KV slots before first user hover."""
        await self.ensure_ready()
        from app.services.languages import resolve_language

        warmup_task = TranslationTaskInput(
            text="Hello.",
            source_language=resolve_language("English"),
            target_language=resolve_language(target_language or "Simplified Chinese"),
            max_parallel_chunks=1,
        )
        async for _ in self._stream_single_segment(warmup_task):
            pass

    async def stream_translate(
        self,
        task: TranslationTaskInput,
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        await self.ensure_ready()

        effective_max_chunks = (
            min(self.parallel_slots, max(1, task.max_parallel_chunks))
            if (
                self.settings.enable_parallel_chunking
                and task.crop_path is None
                and task.mode not in ("word", "sentence")
            )
            else 1
        )
        if effective_max_chunks > 1:
            plan = build_parallel_chunk_plan(
                task.text, max_chunks=effective_max_chunks
            )
            if len(plan.chunks) > 1:
                async for delta in self._stream_parallel_chunks(
                    task,
                    plan.chunks,
                    plan.separators,
                    cancel_event=cancel_event,
                ):
                    yield delta
                return

        if task.mode == "word" and self.settings.local_mt_profile == "hy-mt":
            async for delta in self._stream_word_with_guard(
                task, cancel_event=cancel_event
            ):
                yield delta
            return

        if task.mode == "sentence" and self.settings.local_mt_profile == "hy-mt":
            async for delta in self._stream_sentence_with_guard(
                task, cancel_event=cancel_event
            ):
                yield delta
            return

        async for delta in self._stream_single_segment(
            task, cancel_event=cancel_event
        ):
            yield delta

    async def _stream_word_with_guard(
        self,
        task: TranslationTaskInput,
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        """Run fast KV-cached contextual word translation with automatic leak/truncation fallback."""
        payload = self._build_standard_chat_payload(task)
        pieces: List[str] = []
        truncated = False
        try:
            async for delta in self._stream_chat_completions(
                payload, cancel_event=cancel_event, allow_truncated=True
            ):
                pieces.append(delta)
        except _TruncatedOutputSignal as sig:
            truncated = True
            if sig.partial:
                pieces.append(sig.partial)

        candidate = _clean_word_output("".join(pieces))
        target_is_zh = task.target_language.family_code.startswith("zh")
        if not truncated and candidate and not _looks_like_leaked_sentence(
            candidate, task.text, target_is_zh=target_is_zh
        ):
            yield candidate
            return

        # Context leaked into a clause or hit token ceiling: run clean bare-word fallback.
        fallback_payload = self._build_hy_mt_bare_word_payload(task)
        fb_pieces: List[str] = []
        try:
            async for delta in self._stream_chat_completions(
                fallback_payload, cancel_event=cancel_event, allow_truncated=True
            ):
                fb_pieces.append(delta)
        except _TruncatedOutputSignal as sig:
            if sig.partial:
                fb_pieces.append(sig.partial)

        fallback_out = _clean_word_output("".join(fb_pieces))
        final_out = fallback_out or candidate
        if final_out:
            yield final_out

    async def _stream_sentence_with_guard(
        self,
        task: TranslationTaskInput,
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        """Run topic-guided single-sentence translation with automatic context-leakage fallback."""
        payload = self._build_standard_chat_payload(task)
        pieces: List[str] = []
        truncated = False
        try:
            async for delta in self._stream_chat_completions(
                payload, cancel_event=cancel_event, allow_truncated=True
            ):
                pieces.append(delta)
        except _TruncatedOutputSignal as sig:
            truncated = True
            if sig.partial:
                pieces.append(sig.partial)

        candidate = "".join(pieces).strip()
        target_is_zh = task.target_language.family_code.startswith("zh")
        if not truncated and candidate and not _looks_like_leaked_context(
            candidate,
            task.text,
            task.context_text,
            target_is_zh=target_is_zh,
        ):
            yield candidate
            return

        # Fallback: translate the target sentence alone with zero extra context.
        fallback_payload = self._build_hy_mt_bare_segment_payload(task)
        fb_pieces: List[str] = []
        try:
            async for delta in self._stream_chat_completions(
                fallback_payload, cancel_event=cancel_event, allow_truncated=True
            ):
                fb_pieces.append(delta)
        except _TruncatedOutputSignal as sig:
            if sig.partial:
                fb_pieces.append(sig.partial)

        fallback_out = "".join(fb_pieces).strip()
        final_out = fallback_out or candidate
        if final_out:
            yield final_out

    async def _stream_single_segment(
        self,
        task: TranslationTaskInput,
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        # llama-server's OpenAI /v1/chat/completions schema parser strips custom
        # TranslateGemma keys (`source_lang_code` / `target_lang_code`) from content[],
        # so always send the canonical Gemma 3 turn-formatted prompt directly to /completion.
        if self.settings.local_mt_profile == "translategemma":
            async for delta in self._stream_raw_completion(
                self._build_translategemma_raw_payload(task),
                cancel_event=cancel_event,
            ):
                yield delta
            return

        payload = self._build_standard_chat_payload(task)
        async for delta in self._stream_chat_completions(
            payload, cancel_event=cancel_event
        ):
            yield delta

    async def _stream_parallel_chunks(
        self,
        parent_task: TranslationTaskInput,
        chunks: List[str],
        separators: List[str],
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        shared_cancel = asyncio.Event()
        bridge_task: Optional[asyncio.Task[None]] = None
        if cancel_event is not None:
            if cancel_event.is_set():
                raise asyncio.CancelledError()

            async def _bridge() -> None:
                await cancel_event.wait()
                shared_cancel.set()

            bridge_task = asyncio.create_task(_bridge())

        queues: List[asyncio.Queue[object]] = [
            asyncio.Queue() for _ in range(len(chunks))
        ]
        sentinel = object()

        async def _run_chunk(idx: int, chunk_text: str) -> None:
            sub_task = TranslationTaskInput(
                text=chunk_text,
                source_language=parent_task.source_language,
                target_language=parent_task.target_language,
                crop_path=None,
                max_parallel_chunks=1,
                context_text=parent_task.context_text,
                mode=parent_task.mode,
                focus_word=parent_task.focus_word,
            )
            try:
                async for piece in self._stream_single_segment(
                    sub_task, cancel_event=shared_cancel
                ):
                    await queues[idx].put(piece)
                await queues[idx].put(sentinel)
            except BaseException as exc:
                shared_cancel.set()
                await queues[idx].put(exc)

        workers = [
            asyncio.create_task(_run_chunk(i, text))
            for i, text in enumerate(chunks)
        ]
        cjk_mode = parent_task.target_language.family_code in {
            "zh-Hans",
            "zh-Hant",
            "ja",
        }

        try:
            prev_emitted = ""
            for idx in range(len(chunks)):
                buf_parts: List[str] = []
                first_piece = True
                while True:
                    item = await queues[idx].get()
                    if item is sentinel:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    piece_str = str(item)
                    if not piece_str:
                        continue
                    if first_piece:
                        piece_str = piece_str.lstrip(" \t\r\n")
                        if not piece_str:
                            continue
                        first_piece = False
                        if idx > 0 and prev_emitted:
                            orig_sep = (
                                separators[idx - 1]
                                if idx - 1 < len(separators)
                                else " "
                            )
                            joiner = (
                                "\n"
                                if orig_sep == "\n"
                                else _prose_joiner_for_pair(
                                    prev_emitted, piece_str, cjk_mode=cjk_mode
                                )
                            )
                            if joiner:
                                yield joiner
                    buf_parts.append(piece_str)
                    yield piece_str
                segment_out = "".join(buf_parts).rstrip()
                if segment_out:
                    prev_emitted = segment_out
        finally:
            shared_cancel.set()
            if bridge_task is not None:
                bridge_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bridge_task
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    async def _spawn_server(self) -> None:
        if self._process is not None and self._process.poll() is None:
            await self.shutdown()

        llama_bin = self.settings.llama_binary_resolved
        if not llama_bin:
            raise ApiError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "llama-server executable was not found in PATH.",
            )

        effective_ctx = max(
            self.settings.llama_ctx_size, self.parallel_slots * 2048
        )
        args: List[str] = [
            llama_bin,
            "--model",
            str(self.settings.local_model_path),
            "--alias",
            self.model_id,
            "--host",
            self.settings.llama_server_host,
            "--port",
            str(self.settings.llama_server_port),
            "--ctx-size",
            str(effective_ctx),
            "--n-gpu-layers",
            str(self.settings.llama_gpu_layers),
            "--parallel",
            str(self.parallel_slots),
            "--threads",
            str(self.settings.llama_threads),
            "--threads-batch",
            str(self.settings.llama_threads_batch),
            "--no-webui",
            "--jinja",
        ]
        if self.parallel_slots > 1:
            args.append("--cont-batching")
        if self.settings.llama_flash_attn:
            args.extend(["--flash-attn", "on"])
        if (
            self.settings.llama_kv_cache_type
            and self.settings.llama_kv_cache_type.lower() != "f16"
        ):
            args.extend(
                [
                    "--cache-type-k",
                    self.settings.llama_kv_cache_type,
                    "--cache-type-v",
                    self.settings.llama_kv_cache_type,
                ]
            )
        if (
            self.settings.llama_swa_full
            and self.settings.local_mt_profile == "translategemma"
        ):
            args.append("--swa-full")
        if self.settings.local_mt_profile == "hy-mt":
            # Ensure Hunyuan Hy-MT3 always stops on <|hy_place_holder_no_2|> (120020),
            # even when convert_hf_to_gguf.py exports a fine-tuned checkpoint with eos_token_id=3.
            args.extend(["--override-kv", "tokenizer.ggml.eos_token_id=int:120020"])
        if self.settings.llama_cache_reuse > 0:
            args.extend(["--cache-reuse", str(self.settings.llama_cache_reuse)])
        if (
            self.settings.local_mmproj_path is not None
            and self.settings.local_mmproj_path.is_file()
        ):
            args.extend(["--mmproj", str(self.settings.local_mmproj_path)])

        log_dir = self.settings.data_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file_path = log_dir / "llama-server.log"
        log_handle = log_file_path.open("ab")

        logger.info(
            "Starting managed llama-server on %s:%s with model %s",
            self.settings.llama_server_host,
            self.settings.llama_server_port,
            self.settings.local_model_path.name,
        )
        try:
            self._process = subprocess.Popen(
                args,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=(os.name != "nt"),
            )
        finally:
            log_handle.close()

        deadline = time.monotonic() + self.settings.llama_startup_timeout_seconds
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                tail = _tail_file(log_file_path)
                self._process = None
                raise ApiError(
                    ErrorCode.PROVIDER_REQUEST_FAILED,
                    "Local llama-server exited during startup.",
                    tail,
                )
            if await self._probe_server_health():
                logger.info("Managed llama-server is healthy and ready.")
                return
            await asyncio.sleep(0.25)

        await self.shutdown()
        raise ApiError(
            ErrorCode.PROVIDER_TIMEOUT,
            "Timed out waiting for local llama-server to load the GGUF model.",
        )

    async def _probe_server_health(self) -> bool:
        try:
            client = await self._get_http_client()
            response = await client.get(
                f"{self.base_url}/health", timeout=httpx.Timeout(1.5)
            )
            if response.status_code == 200:
                data = response.json()
                return data.get("status") in {"ok", None}
            return False
        except Exception:
            return False

    async def _stream_chat_completions(
        self,
        payload: Dict[str, Any],
        *,
        cancel_event: Optional[asyncio.Event] = None,
        allow_truncated: bool = False,
    ) -> AsyncIterator[str]:
        endpoint = f"{self.base_url}/v1/chat/completions"

        try:
            client = await self._get_http_client()
            async with client.stream("POST", endpoint, json=payload) as response:
                if response.status_code in {400, 422, 500}:
                    error_body = (await response.aread()).decode(
                        "utf-8", errors="replace"
                    )
                    if (
                        "template" in error_body.lower()
                        or "iterable" in error_body.lower()
                        or "source_lang_code" in error_body.lower()
                        or response.status_code in {400, 500}
                    ):
                        raise _TemplateCompatibilityError(error_body[:400])
                    raise ApiError(
                        ErrorCode.PROVIDER_REQUEST_FAILED,
                        "Local llama-server rejected the translation request.",
                        error_body[:400],
                    )
                response.raise_for_status()

                watcher = _start_abort_watcher(response, cancel_event)
                try:
                    finish_reason: Optional[str] = None
                    async for line in response.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            raise asyncio.CancelledError()
                        stripped = line.strip()
                        if not stripped or not stripped.startswith("data:"):
                            continue
                        raw_data = stripped[5:].strip()
                        if raw_data == "[DONE]":
                            break
                        chunk = json.loads(raw_data)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                        delta = _extract_delta_text(choice.get("delta", {}))
                        if delta:
                            yield delta

                    if finish_reason == "length":
                        if allow_truncated:
                            raise _TruncatedOutputSignal()
                        raise ApiError(
                            ErrorCode.PROVIDER_OUTPUT_TRUNCATED,
                            "Local model output reached LOCAL_MAX_TOKENS limit.",
                        )
                finally:
                    if watcher is not None:
                        watcher.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await watcher
        except _TruncatedOutputSignal:
            raise
        except _TemplateCompatibilityError:
            raise
        except asyncio.CancelledError:
            raise
        except ApiError:
            raise
        except httpx.TimeoutException as exc:
            raise ApiError(
                ErrorCode.PROVIDER_TIMEOUT,
                "Local translation inference timed out.",
            ) from exc
        except httpx.HTTPError as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError() from exc
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "Local llama-server request failed.",
                str(exc),
            ) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ApiError(
                ErrorCode.PROVIDER_INVALID_RESPONSE,
                "Local llama-server returned an unexpected payload.",
            ) from exc

    async def _stream_raw_completion(
        self,
        payload: Dict[str, Any],
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]:
        endpoint = f"{self.base_url}/completion"

        try:
            client = await self._get_http_client()
            async with client.stream("POST", endpoint, json=payload) as response:
                response.raise_for_status()
                watcher = _start_abort_watcher(response, cancel_event)
                try:
                    async for line in response.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            raise asyncio.CancelledError()
                        stripped = line.strip()
                        if not stripped or not stripped.startswith("data:"):
                            continue
                        raw_data = stripped[5:].strip()
                        if raw_data == "[DONE]":
                            break
                        chunk = json.loads(raw_data)
                        content = chunk.get("content")
                        if isinstance(content, str) and content:
                            yield content
                        if chunk.get("truncated") or chunk.get("stop_type") == "limit":
                            raise ApiError(
                                ErrorCode.PROVIDER_OUTPUT_TRUNCATED,
                                "Local model output reached LOCAL_MAX_TOKENS limit.",
                            )
                        if chunk.get("stop") is True:
                            break
                finally:
                    if watcher is not None:
                        watcher.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await watcher
        except asyncio.CancelledError:
            raise
        except ApiError:
            raise
        except httpx.TimeoutException as exc:
            raise ApiError(
                ErrorCode.PROVIDER_TIMEOUT,
                "Local translation inference timed out.",
            ) from exc
        except httpx.HTTPError as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError() from exc
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "Local llama-server completion request failed.",
                str(exc),
            ) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ApiError(
                ErrorCode.PROVIDER_INVALID_RESPONSE,
                "Local llama-server returned an invalid completion payload.",
            ) from exc

    def _build_translategemma_structured_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        return {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": task.source_language.gemma_code,
                            "target_lang_code": task.target_language.gemma_code,
                            "text": task.text,
                        }
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": self.settings.local_max_tokens,
            "stream": True,
        }

    def _build_translategemma_raw_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        src_name = task.source_language.canonical_name
        src_code = task.source_language.gemma_code
        tgt_name = task.target_language.canonical_name
        tgt_code = task.target_language.gemma_code
        ctx = task.context_text.strip()
        ctx_block = (
            f"Article background context (use only for terminology and sense disambiguation; do NOT translate this background):\n{ctx}\n\n"
            if ctx
            else ""
        )
        unit_instruction = (
            f"Translate ONLY the single lexical term below into its precise {tgt_name} meaning in this article context, without commentary:"
            if task.mode == "word"
            else f"Please translate the following {src_name} text into {tgt_name}:"
        )
        prompt = (
            "<start_of_turn>user\n"
            f"You are a professional {src_name} ({src_code}) to {tgt_name} ({tgt_code}) translator. "
            f"Your goal is to accurately convey the meaning and nuances of the original {src_name} text "
            f"while adhering to {tgt_name} grammar, vocabulary, and cultural sensitivities.\n"
            f"Produce only the {tgt_name} translation, without any additional explanations or commentary.\n"
            f"{ctx_block}"
            f"{unit_instruction}\n\n\n"
            f"{task.text}<end_of_turn>\n"
            "<start_of_turn>model\n"
        )
        n_predict = (
            min(self.settings.local_max_tokens, 64)
            if task.mode == "word"
            else _compute_max_tokens(task.text, self.settings.local_max_tokens)
        )
        return {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.1,
            "top_k": 4,
            "stop": ["<end_of_turn>", "<eos>"],
            "cache_prompt": True,
            "stream": True,
        }

    def _build_hy_mt_bare_word_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        involves_zh = task.source_language.family_code.startswith(
            "zh"
        ) or task.target_language.family_code.startswith("zh")
        if involves_zh:
            prompt = (
                f"将以下文本翻译为{task.target_language.hy_mt_zh_name}，"
                f"注意只需要输出翻译后的结果，不要额外解释：\n\n{task.text}"
            )
        else:
            prompt = (
                f"Translate the following segment into {task.target_language.hy_mt_en_name}, "
                f"without additional explanation.\n\n{task.text}"
            )
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 0.8,
            "top_k": 4,
            "repeat_penalty": 1.05,
            "max_tokens": min(self.settings.local_max_tokens, 24),
            "stop": ["\n", "。", "；"],
            "cache_prompt": True,
            "stream": True,
        }

    def _build_hy_mt_contextual_word_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        title, sentence = _extract_title_and_sentence(task.context_text)
        marked_sent = _highlight_focus_word(sentence, task.text) if sentence else ""
        target_is_zh = task.target_language.family_code.startswith("zh")
        tgt_zh = task.target_language.hy_mt_zh_name
        tgt_en = task.target_language.hy_mt_en_name

        if target_is_zh:
            header = f"仅翻译语境中【】标记的单个词，只输出最贴合语境的简短{tgt_zh}词义："
            user_lines = [header]
            if title:
                user_lines.append(f"主题：{title}")
            if marked_sent:
                user_lines.append(f"语境：{marked_sent}")
            user_lines.append(f"目标词：{task.text}")
            messages = [
                {
                    "role": "user",
                    "content": f"{header}\n主题：Operating Systems\n语境：System calls enter the 【kernel】 safely.\n目标词：kernel",
                },
                {"role": "assistant", "content": "内核"},
                {
                    "role": "user",
                    "content": f"{header}\n主题：Hydrology\n语境：Water erodes the outer 【bank】 rapidly.\n目标词：bank",
                },
                {"role": "assistant", "content": "河岸"},
                {
                    "role": "user",
                    "content": f"{header}\n主题：Software Engineering\n语境：Automated checks 【flag】 potential bugs before release.\n目标词：flag",
                },
                {"role": "assistant", "content": "标记"},
                {
                    "role": "user",
                    "content": f"{header}\n主题：Statistics\n语境：【Prior】 beliefs update after observing data.\n目标词：Prior",
                },
                {"role": "assistant", "content": "先验"},
                {"role": "user", "content": "\n".join(user_lines)},
            ]
        else:
            header = (
                f"Translate ONLY the single word marked with 【】 into its exact concise {tgt_en} meaning in context:"
            )
            user_lines = [header]
            if title:
                user_lines.append(f"Topic: {title}")
            if marked_sent:
                user_lines.append(f"Context: {marked_sent}")
            user_lines.append(f"Target word: {task.text}")
            messages = [
                {
                    "role": "user",
                    "content": f"{header}\nTopic: Operating Systems\nContext: 系统调用安全进入【内核】。\nTarget word: 内核",
                },
                {"role": "assistant", "content": "kernel"},
                {
                    "role": "user",
                    "content": f"{header}\nTopic: Statistics\nContext: 【先验】信念在观测数据后更新。\nTarget word: 先验",
                },
                {"role": "assistant", "content": "prior"},
                {"role": "user", "content": "\n".join(user_lines)},
            ]

        return {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 0.8,
            "top_k": 4,
            "repeat_penalty": 1.05,
            "max_tokens": min(self.settings.local_max_tokens, 24),
            "stop": ["\n", "。", "；", "，", ","],
            "cache_prompt": True,
            "stream": True,
        }

    def _build_hy_mt_bare_segment_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        max_tokens = _compute_max_tokens(task.text, self.settings.local_max_tokens)
        involves_zh = task.source_language.family_code.startswith(
            "zh"
        ) or task.target_language.family_code.startswith("zh")
        unit_zh = "句子" if task.mode == "sentence" else "文本"
        unit_en = "sentence" if task.mode == "sentence" else "segment"
        if involves_zh:
            prompt = (
                f"将以下{unit_zh}翻译为{task.target_language.hy_mt_zh_name}，"
                f"注意只需要输出翻译后的结果，不要额外解释：\n\n{task.text}"
            )
        else:
            prompt = (
                f"Translate the following {unit_en} into {task.target_language.hy_mt_en_name}, "
                f"without additional explanation.\n\n{task.text}"
            )
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_p": 0.8,
            "top_k": 4,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "stream": True,
        }

    def _build_hy_mt_contextual_sentence_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        """Single-turn topic-anchored prompt: passes only the concise document title (never multi-sentence prose) so 1.8B HY-MT cannot leak sibling sentences."""
        topic = _extract_hy_mt_topic_hint(task.context_text)
        if not topic:
            return self._build_hy_mt_bare_segment_payload(task)

        max_tokens = _compute_max_tokens(task.text, self.settings.local_max_tokens)
        involves_zh = task.source_language.family_code.startswith(
            "zh"
        ) or task.target_language.family_code.startswith("zh")
        if involves_zh:
            prompt = (
                f"参考主题：{topic}\n"
                f"将以下句子翻译为{task.target_language.hy_mt_zh_name}，"
                f"注意只需要输出该句的翻译结果，不要翻译主题，不要额外解释：\n\n"
                f"{task.text}"
            )
        else:
            prompt = (
                f"Topic (do NOT translate): {topic}\n"
                f"Translate ONLY the following sentence into {task.target_language.hy_mt_en_name}, "
                f"without translating the topic or adding explanation:\n\n"
                f"{task.text}"
            )
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_p": 0.8,
            "top_k": 4,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "stream": True,
        }

    def _build_standard_chat_payload(
        self, task: TranslationTaskInput
    ) -> Dict[str, Any]:
        max_tokens = (
            min(self.settings.local_max_tokens, 24)
            if task.mode == "word"
            else _compute_max_tokens(task.text, self.settings.local_max_tokens)
        )
        ctx = task.context_text.strip()
        if self.settings.local_mt_profile == "hy-mt":
            if task.mode == "word":
                return (
                    self._build_hy_mt_contextual_word_payload(task)
                    if ctx
                    else self._build_hy_mt_bare_word_payload(task)
                )
            if task.mode == "sentence":
                return (
                    self._build_hy_mt_contextual_sentence_payload(task)
                    if ctx
                    else self._build_hy_mt_bare_segment_payload(task)
                )
            topic = _extract_hy_mt_topic_hint(ctx)
            if not topic:
                return self._build_hy_mt_bare_segment_payload(task)
            involves_zh = task.source_language.family_code.startswith(
                "zh"
            ) or task.target_language.family_code.startswith("zh")
            if involves_zh:
                prompt = (
                    f"参考主题：{topic}\n"
                    f"将以下文本翻译为{task.target_language.hy_mt_zh_name}，"
                    f"注意只需要输出翻译后的结果，不要翻译主题，不要额外解释：\n\n"
                    f"{task.text}"
                )
            else:
                prompt = (
                    f"Topic (do NOT translate): {topic}\n"
                    f"Translate ONLY the following segment into {task.target_language.hy_mt_en_name}, "
                    f"without translating the topic or adding explanation:\n\n"
                    f"{task.text}"
                )
            return {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "top_p": 0.8,
                "top_k": 4,
                "repeat_penalty": 1.05,
                "max_tokens": max_tokens,
                "cache_prompt": True,
                "stream": True,
            }

        system_prompt = (
            "You are a professional academic terminology translator. "
            "Given article context, output ONLY the exact meaning of the target word/term in the target language without commentary."
            if task.mode == "word"
            else (
                "You are a professional document translation engine. "
                "Translate the user's paragraph faithfully into the target language using the article context for accuracy. "
                "Preserve paragraph order, numbers, citations, symbols, and list line breaks. "
                "Output only the translated text without commentary."
            )
        )
        ctx_prefix = f"Article context (do not translate):\n{ctx}\n\n" if ctx else ""
        return {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": (
                        f"Source language: {task.source_language.canonical_name}\n"
                        f"Target language: {task.target_language.canonical_name}\n\n"
                        f"{ctx_prefix}"
                        f"Target text:\n{task.text}"
                        if ctx
                        else (
                            f"Source language: {task.source_language.canonical_name}\n"
                            f"Target language: {task.target_language.canonical_name}\n\n"
                            f"{task.text}"
                        )
                    ),
                },
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "stream": True,
        }


def _compute_max_tokens(source_text: str, ceiling: int) -> int:
    estimated = max(96, int(len(source_text) * 2.0) + 64)
    return min(ceiling, estimated)


class _TemplateCompatibilityError(Exception):
    pass


class _TruncatedOutputSignal(Exception):
    def __init__(self, partial: str = "") -> None:
        super().__init__("truncated")
        self.partial = partial


def _extract_hy_mt_topic_hint(context_text: str) -> str:
    """Extract only a concise document title for 1.8B HY-MT (never multi-sentence prose)."""
    if not context_text:
        return ""
    for raw_line in context_text.splitlines():
        line = raw_line.strip()
        if line.startswith("Document title:"):
            title = line.split(":", 1)[1].strip().rstrip(".…")
            return title[:120]
    return ""


def _extract_digits_set(text: str) -> set[str]:
    compact = re.sub(r"(?<=\d)[,\s](?=\d)", "", text)
    return {m for m in re.findall(r"\d{2,}", compact)}


def _looks_like_leaked_context(
    output: str,
    source_text: str,
    context_text: str,
    *,
    target_is_zh: bool,
) -> bool:
    if not output:
        return True
    # Truncation ellipsis leaked from truncated context (e.g. "...").
    if (output.endswith("……") or output.endswith("...")) and (
        "..." not in source_text and "……" not in source_text
    ):
        return True
    # Numbers that only appeared in context (not in source_text) leaked into output.
    if context_text:
        src_nums = _extract_digits_set(source_text)
        ctx_only_nums = _extract_digits_set(context_text) - src_nums
        if ctx_only_nums and (_extract_digits_set(output) & ctx_only_nums):
            return True
    # Multiple sentences emitted for a single short sentence.
    if target_is_zh:
        zh_sentence_ends = len(re.findall(r"[。！？]", output))
        if zh_sentence_ends >= 2 and len(source_text) < 180:
            return True
        if len(source_text) >= 24 and len(output) > max(64, int(len(source_text) * 1.45)):
            return True
    return False


def _extract_title_and_sentence(context_text: str) -> Tuple[str, str]:
    title = ""
    sentence = ""
    fallback_lines: List[str] = []
    for raw_line in context_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Document title:"):
            title = line.split(":", 1)[1].strip()
        elif line.startswith("Enclosing sentence:"):
            sentence = line.split(":", 1)[1].strip()
        elif not line.startswith("Article summary:"):
            fallback_lines.append(line)
    if not sentence and fallback_lines:
        sentence = fallback_lines[-1]
    return title, sentence


def _highlight_focus_word(sentence: str, word: str) -> str:
    cleaned = word.strip()
    if not cleaned or not sentence:
        return sentence
    return re.sub(
        rf"(?<!\w)({re.escape(cleaned)})(?!\w)",
        r"【\1】",
        sentence,
        count=1,
        flags=re.IGNORECASE,
    )


def _clean_word_output(raw: str) -> str:
    cleaned = raw.strip().strip("【】「」『』\"'“”‘’()（）")
    cleaned = re.sub(r"^(?:目标词|词义|译文|翻译)[:：]\s*", "", cleaned).strip()
    return cleaned


def _looks_like_leaked_sentence(
    output: str, source_word: str, *, target_is_zh: bool
) -> bool:
    if not output:
        return True
    if any(ch in output for ch in ("。", "！", "？", "\n")):
        return True
    if target_is_zh:
        if len(output) > 7:
            return True
        if len(output) >= 6 and output[0] in "将把对在由从为若当如":
            return True
        if " " in output and len(output) > 6:
            return True
    else:
        if len(output.split()) > max(4, len(source_word.split()) + 3):
            return True
    return False


def _start_abort_watcher(
    response: httpx.Response, cancel_event: Optional[asyncio.Event]
) -> Optional[asyncio.Task[None]]:
    if cancel_event is None:
        return None

    async def _watch() -> None:
        await cancel_event.wait()
        with contextlib.suppress(Exception):
            await response.aclose()

    return asyncio.create_task(_watch())


def _extract_delta_text(delta: Any) -> str:
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return ""


def _tail_file(path: os.PathLike[str], max_bytes: int = 1200) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes), os.SEEK_SET)
            return handle.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""
