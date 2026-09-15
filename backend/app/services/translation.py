from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.schemas import ProviderConfig, TranslationItem
from app.services.documents import DocumentStore, StoredBlock


logger = logging.getLogger(__name__)

DEEPSEEK_HOST = "api.deepseek.com"
DEEPSEEK_FLASH_MODEL = "deepseek-flash"
REASONING_EFFORT_VALUES = ("low", "high", "max")


@dataclass(frozen=True)
class ProviderSettings:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float
    reasoning_enabled: bool
    reasoning_effort: str


@dataclass(frozen=True)
class TranslationCacheKey:
    document_id: str
    block_id: str
    source_language: str
    target_language: str
    provider_base_url: str
    provider_model: str
    reasoning_enabled: bool
    reasoning_effort: str


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_reasoning: bool
    supports_reasoning_effort: bool
    reasoning_effort_values: tuple[str, ...]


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
    provider: ProviderSettings
    generation: int


class TranslationService:
    def __init__(self, settings: Settings, store: DocumentStore) -> None:
        self.settings = settings
        self.store = store
        self._cache: dict[TranslationCacheKey, str] = {}
        self._inflight: dict[TranslationCacheKey, asyncio.Task[str]] = {}
        self._document_generation: dict[str, int] = {}
        self._cache_lock = threading.Lock()

    async def translate_blocks(
        self,
        document_id: str,
        block_ids: List[str],
        target_language: str,
        source_language: str,
        provider_override: Optional[ProviderConfig],
    ) -> List[TranslationItem]:
        provider = self._resolve_provider(provider_override)
        blocks = self.store.get_blocks(document_id, block_ids)
        semaphore = asyncio.Semaphore(self.settings.llm_max_concurrency)

        async def translate_one(block: StoredBlock) -> TranslationItem:
            cache_key = self._cache_key(
                document_id=document_id,
                block_id=block.block_id,
                source_language=source_language,
                target_language=target_language,
                provider=provider,
            )
            text = await self._translate_cached(
                cache_key=cache_key,
                document_id=document_id,
                block=block,
                provider=provider,
                source_language=source_language,
                target_language=target_language,
                semaphore=semaphore,
            )
            return TranslationItem(block_id=block.block_id, text=text)

        return await asyncio.gather(*(translate_one(block) for block in blocks))

    def prepare_translation_stream(
        self,
        document_id: str,
        block_ids: List[str],
        target_language: str,
        source_language: str,
        provider_override: Optional[ProviderConfig],
    ) -> PreparedTranslationStream:
        provider = self._resolve_provider(provider_override)
        blocks = self.store.get_blocks(document_id, block_ids)
        for block in blocks:
            self.store.crop_path(document_id, block)
        with self._cache_lock:
            generation = self._document_generation.get(document_id, 0)
        return PreparedTranslationStream(
            document_id=document_id,
            blocks=blocks,
            target_language=target_language,
            source_language=source_language,
            provider=provider,
            generation=generation,
        )

    async def stream_translations(
        self, prepared: PreparedTranslationStream
    ) -> AsyncIterator[Dict[str, Any]]:
        for block in prepared.blocks:
            cache_key = self._cache_key(
                document_id=prepared.document_id,
                block_id=block.block_id,
                source_language=prepared.source_language,
                target_language=prepared.target_language,
                provider=prepared.provider,
            )
            with self._cache_lock:
                cached = self._cache.get(cache_key)

            yield {
                "type": "start",
                "block_id": block.block_id,
                "target_language": prepared.target_language,
            }
            if cached is not None:
                yield {
                    "type": "delta",
                    "block_id": block.block_id,
                    "text": cached,
                }
                yield {
                    "type": "done",
                    "block_id": block.block_id,
                    "text": cached,
                    "cached": True,
                }
                continue

            chunks: List[str] = []
            try:
                crop_path = self.store.crop_path(prepared.document_id, block)
                image_data = base64.b64encode(crop_path.read_bytes()).decode("ascii")
                messages = self._translation_messages(
                    image_data,
                    prepared.target_language,
                    prepared.source_language,
                )
                async for delta in self._stream_provider(prepared.provider, messages):
                    chunks.append(delta)
                    yield {
                        "type": "delta",
                        "block_id": block.block_id,
                        "text": delta,
                    }
                final_text = "".join(chunks).strip()
                if not final_text:
                    raise ApiError(
                        ErrorCode.PROVIDER_REQUEST_FAILED,
                        "The translation provider returned an empty response.",
                    )
                with self._cache_lock:
                    if (
                        self._document_generation.get(prepared.document_id, 0)
                        == prepared.generation
                    ):
                        self._cache[cache_key] = final_text
                yield {
                    "type": "done",
                    "block_id": block.block_id,
                    "text": final_text,
                    "cached": False,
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

    async def _stream_provider(
        self,
        provider: ProviderSettings,
        messages: List[dict[str, Any]],
    ) -> AsyncIterator[str]:
        endpoint = provider.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(provider.timeout_seconds)
            ) as client:
                async with client.stream(
                    "POST",
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {provider.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=self._provider_payload(
                        provider,
                        messages,
                        self._request_max_tokens(provider),
                        stream=True,
                    ),
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        data = line.strip()
                        if not data or not data.startswith("data:"):
                            continue
                        data = data[5:].strip()
                        if data == "[DONE]":
                            break
                        delta = self._extract_stream_delta(json.loads(data))
                        if delta:
                            yield delta
        except httpx.TimeoutException as exc:
            raise ApiError(
                ErrorCode.PROVIDER_TIMEOUT,
                "The translation provider timed out.",
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider rejected the request.",
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider request failed.",
            ) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider returned an invalid response.",
            ) from exc

    @staticmethod
    def _extract_stream_delta(payload: Any) -> str:
        content = payload["choices"][0]["delta"]["content"]
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        raise ValueError("Unsupported streaming chat completion content")

    async def _translate_cached(
        self,
        cache_key: TranslationCacheKey,
        document_id: str,
        block: StoredBlock,
        provider: ProviderSettings,
        source_language: str,
        target_language: str,
        semaphore: asyncio.Semaphore,
    ) -> str:
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
            task = self._inflight.get(cache_key)
            if task is None:
                generation = self._document_generation.get(document_id, 0)
                task = asyncio.create_task(
                    self._fetch_and_cache(
                        cache_key=cache_key,
                        document_id=document_id,
                        generation=generation,
                        block=block,
                        provider=provider,
                        source_language=source_language,
                        target_language=target_language,
                        semaphore=semaphore,
                    )
                )
                self._inflight[cache_key] = task

        try:
            return await task
        finally:
            with self._cache_lock:
                if self._inflight.get(cache_key) is task:
                    self._inflight.pop(cache_key, None)

    async def _fetch_and_cache(
        self,
        cache_key: TranslationCacheKey,
        document_id: str,
        generation: int,
        block: StoredBlock,
        provider: ProviderSettings,
        source_language: str,
        target_language: str,
        semaphore: asyncio.Semaphore,
    ) -> str:
        async with semaphore:
            crop_path = self.store.crop_path(document_id, block)
            image_data = base64.b64encode(crop_path.read_bytes()).decode("ascii")
            messages = self._translation_messages(
                image_data, target_language, source_language
            )
            text = await self._perform_translation(provider, messages)

        with self._cache_lock:
            if self._document_generation.get(document_id, 0) == generation:
                self._cache[cache_key] = text
        return text

    async def _perform_translation(
        self,
        provider: ProviderSettings,
        messages: List[dict[str, Any]],
    ) -> str:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(provider.timeout_seconds)
        ) as client:
            return await self._chat_completion(client, provider, messages)

    def invalidate_document(self, document_id: str) -> None:
        with self._cache_lock:
            self._document_generation[document_id] = (
                self._document_generation.get(document_id, 0) + 1
            )
            for key in [
                key for key in self._cache if key.document_id == document_id
            ]:
                self._cache.pop(key, None)
            for key in [
                key for key in self._inflight if key.document_id == document_id
            ]:
                self._inflight.pop(key, None)

    @staticmethod
    def _cache_key(
        document_id: str,
        block_id: str,
        source_language: str,
        target_language: str,
        provider: ProviderSettings,
    ) -> TranslationCacheKey:
        return TranslationCacheKey(
            document_id=document_id,
            block_id=block_id,
            source_language=source_language.strip(),
            target_language=target_language.strip(),
            provider_base_url=provider.base_url.rstrip("/"),
            provider_model=provider.model,
            reasoning_enabled=provider.reasoning_enabled,
            reasoning_effort=provider.reasoning_effort,
        )

    async def test_provider(
        self, provider_override: Optional[ProviderConfig]
    ) -> ProviderTestResult:
        provider = self._resolve_provider(provider_override)
        messages = [
            {
                "role": "system",
                "content": "You are a connection test. Reply with only: OK",
            },
            {"role": "user", "content": "Reply with OK."},
        ]
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(provider.timeout_seconds)
        ) as client:
            content = await self._chat_completion(client, provider, messages)
        return ProviderTestResult(
            model=provider.model,
            message=content,
            capabilities=self.provider_capabilities(provider),
        )

    def _resolve_provider(
        self, provider_override: Optional[ProviderConfig]
    ) -> ProviderSettings:
        override = provider_override
        base_url = (
            str(override.base_url)
            if override and override.base_url
            else self.settings.llm_base_url
        )
        api_key = (
            override.api_key if override and override.api_key else self.settings.llm_api_key
        )
        model = override.model if override and override.model else self.settings.llm_model
        timeout_seconds = (
            override.timeout_seconds
            if override and override.timeout_seconds
            else self.settings.llm_timeout_seconds
        )
        requested_reasoning = bool(
            override.reasoning_enabled if override else False
        )
        requested_effort = (
            override.reasoning_effort
            if override and override.reasoning_effort
            else "low"
        )
        if not base_url or not api_key or not model:
            raise ApiError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "Translation provider configuration is incomplete.",
            )
        capabilities = self._capabilities_for_provider(base_url, model)
        return ProviderSettings(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            reasoning_enabled=(
                requested_reasoning and capabilities.supports_reasoning
            ),
            reasoning_effort=(
                requested_effort
                if capabilities.supports_reasoning_effort
                else "low"
            ),
        )

    @staticmethod
    def _capabilities_for_provider(
        base_url: str, model: str
    ) -> ProviderCapabilities:
        hostname = (urlparse(base_url).hostname or "").lower()
        if hostname == DEEPSEEK_HOST and model == DEEPSEEK_FLASH_MODEL:
            return ProviderCapabilities(
                supports_reasoning=True,
                supports_reasoning_effort=True,
                reasoning_effort_values=REASONING_EFFORT_VALUES,
            )
        return ProviderCapabilities(
            supports_reasoning=False,
            supports_reasoning_effort=False,
            reasoning_effort_values=(),
        )

    def provider_capabilities(
        self, provider: ProviderSettings
    ) -> ProviderCapabilities:
        return self._capabilities_for_provider(provider.base_url, provider.model)

    async def _chat_completion(
        self,
        client: httpx.AsyncClient,
        provider: ProviderSettings,
        messages: List[dict[str, Any]],
    ) -> str:
        endpoint = provider.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        max_tokens = self._request_max_tokens(provider)
        for attempt in range(2):
            started = time.perf_counter()
            try:
                response = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {provider.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=self._provider_payload(
                        provider, messages, max_tokens, stream=False
                    ),
                )
                response.raise_for_status()
                payload = response.json()
            except httpx.TimeoutException as exc:
                raise ApiError(
                    ErrorCode.PROVIDER_TIMEOUT,
                    "The translation provider timed out.",
                ) from exc
            except httpx.HTTPStatusError as exc:
                raise ApiError(
                    ErrorCode.PROVIDER_REQUEST_FAILED,
                    "The translation provider rejected the request.",
                ) from exc
            except httpx.HTTPError as exc:
                raise ApiError(
                    ErrorCode.PROVIDER_REQUEST_FAILED,
                    "The translation provider request failed.",
                ) from exc
            except ValueError as exc:
                raise ApiError(
                    ErrorCode.PROVIDER_INVALID_RESPONSE,
                    "The Provider response structure could not be parsed.",
                ) from exc

            elapsed_seconds = time.perf_counter() - started
            self._log_provider_response(
                payload, elapsed_seconds, attempt + 1, provider
            )
            try:
                return self._extract_content(payload)
            except ApiError as exc:
                if (
                    exc.code == ErrorCode.PROVIDER_OUTPUT_TRUNCATED
                    and attempt == 0
                ):
                    max_tokens = max(
                        self._retry_max_tokens(provider),
                        max_tokens + 1024,
                    )
                    continue
                raise

        raise ApiError(
            ErrorCode.PROVIDER_OUTPUT_TRUNCATED,
            "The Provider output was truncated after retry. Increase LLM_MAX_TOKENS or shorten the paragraph.",
        )

    def _request_max_tokens(self, provider: ProviderSettings) -> int:
        if provider.reasoning_enabled:
            return self.settings.llm_max_tokens * 4
        return self.settings.llm_max_tokens

    def _retry_max_tokens(self, provider: ProviderSettings) -> int:
        if provider.reasoning_enabled:
            return self.settings.llm_retry_max_tokens * 4
        return self.settings.llm_retry_max_tokens

    def _provider_payload(
        self,
        provider: ProviderSettings,
        messages: List[dict[str, Any]],
        max_tokens: int,
        stream: bool,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        capabilities = self.provider_capabilities(provider)
        if capabilities.supports_reasoning:
            payload["thinking"] = {
                "type": "enabled" if provider.reasoning_enabled else "disabled"
            }
        if capabilities.supports_reasoning_effort:
            payload["reasoning_effort"] = provider.reasoning_effort
        if stream:
            payload["stream"] = True
        return payload

    @staticmethod
    def _log_provider_response(
        payload: Any,
        elapsed_seconds: float,
        attempt: int,
        provider: ProviderSettings,
    ) -> None:
        finish_reason = None
        content_type = type(None).__name__
        has_reasoning_content = False
        usage = None
        reasoning_tokens = None
        completion_tokens = None
        if isinstance(payload, dict):
            usage = payload.get("usage")
            if isinstance(usage, dict):
                completion_tokens = usage.get("completion_tokens")
                details = usage.get("completion_tokens_details")
                if isinstance(details, dict):
                    reasoning_tokens = details.get("reasoning_tokens")
                if reasoning_tokens is None:
                    reasoning_tokens = usage.get("reasoning_tokens")
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0]
                if isinstance(choice, dict):
                    finish_reason = choice.get("finish_reason")
                    message = choice.get("message")
                    if isinstance(message, dict):
                        content_type = type(message.get("content")).__name__
                        has_reasoning_content = bool(
                            message.get("reasoning_content")
                        )
        logger.info(
            "Provider response attempt=%s reasoning_enabled=%s reasoning_effort=%s reasoning_tokens=%s completion_tokens=%s finish_reason=%s content_type=%s has_reasoning_content=%s elapsed_seconds=%.3f",
            attempt,
            provider.reasoning_enabled,
            provider.reasoning_effort,
            reasoning_tokens,
            completion_tokens,
            finish_reason,
            content_type,
            has_reasoning_content,
            elapsed_seconds,
        )

    @staticmethod
    def _translation_messages(
        image_base64: str, target_language: str, source_language: str
    ) -> List[dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are a professional document translation engine. "
                    "Translate the paragraph image faithfully into the target language. "
                    "Preserve paragraph order, meaning, numbers, symbols, citations, and inline notation. "
                    "Preserve original line breaks, paragraph separation, and bullet/list structure whenever possible. "
                    "Use newline characters inside the returned text instead of collapsing separate lines into one line. "
                    "Do not add commentary, headings, Markdown fences, or explanations. "
                    "Return only the translated paragraph."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Source language: {source_language}. "
                            f"Target language: {target_language}."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        },
                    },
                ],
            },
        ]

    @staticmethod
    def _extract_content(payload: Any) -> str:
        if not isinstance(payload, dict):
            raise ApiError(
                ErrorCode.PROVIDER_INVALID_RESPONSE,
                "The Provider response structure could not be parsed.",
            )
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ApiError(
                ErrorCode.PROVIDER_INVALID_RESPONSE,
                "The Provider response structure could not be parsed.",
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ApiError(
                ErrorCode.PROVIDER_INVALID_RESPONSE,
                "The Provider response structure could not be parsed.",
            )
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ApiError(
                ErrorCode.PROVIDER_INVALID_RESPONSE,
                "The Provider response structure could not be parsed.",
            )

        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            raise ApiError(
                ErrorCode.PROVIDER_OUTPUT_TRUNCATED,
                "The Provider output was truncated by max_tokens. Increase LLM_MAX_TOKENS or shorten the paragraph.",
            )

        content = message.get("content")
        if isinstance(content, str):
            text = content.strip()
            if text:
                return text
            raise ApiError(
                ErrorCode.PROVIDER_EMPTY_CONTENT,
                "The Provider returned no final translation content.",
            )
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            text = "".join(parts).strip()
            if text:
                return text
            raise ApiError(
                ErrorCode.PROVIDER_EMPTY_CONTENT,
                "The Provider returned no final translation content.",
            )
        if content is None:
            raise ApiError(
                ErrorCode.PROVIDER_EMPTY_CONTENT,
                "The Provider returned no final translation content.",
            )
        raise ApiError(
            ErrorCode.PROVIDER_INVALID_RESPONSE,
            "The Provider response structure could not be parsed.",
        )
