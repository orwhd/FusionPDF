from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from typing import Any, List, Optional

import httpx

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.schemas import ProviderConfig, TranslationItem
from app.services.documents import DocumentStore, StoredBlock


@dataclass(frozen=True)
class ProviderSettings:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float


class TranslationService:
    def __init__(self, settings: Settings, store: DocumentStore) -> None:
        self.settings = settings
        self.store = store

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

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(provider.timeout_seconds)
        ) as client:

            async def translate_one(block: StoredBlock) -> TranslationItem:
                async with semaphore:
                    crop_path = self.store.crop_path(document_id, block)
                    image_data = base64.b64encode(crop_path.read_bytes()).decode("ascii")
                    messages = self._translation_messages(
                        image_data, target_language, source_language
                    )
                    text = await self._chat_completion(client, provider, messages)
                    return TranslationItem(block_id=block.block_id, text=text)

            return await asyncio.gather(*(translate_one(block) for block in blocks))

    async def test_provider(
        self, provider_override: Optional[ProviderConfig]
    ) -> tuple[str, str]:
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
        return provider.model, content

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
        if not base_url or not api_key or not model:
            raise ApiError(
                ErrorCode.PROVIDER_NOT_CONFIGURED,
                "Translation provider configuration is incomplete.",
            )
        return ProviderSettings(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    async def _chat_completion(
        self,
        client: httpx.AsyncClient,
        provider: ProviderSettings,
        messages: List[dict[str, Any]],
    ) -> str:
        endpoint = provider.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        try:
            response = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {provider.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": provider.model,
                    "messages": messages,
                    "max_tokens": self.settings.llm_max_tokens,
                },
            )
            response.raise_for_status()
            content = self._extract_content(response.json())
        except httpx.TimeoutException as exc:
            raise ApiError(
                ErrorCode.PROVIDER_TIMEOUT, "The translation provider timed out."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500] if exc.response is not None else None
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider rejected the request.",
                detail,
            ) from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider request failed.",
                str(exc),
            ) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider returned an invalid response.",
            ) from exc

        if not content:
            raise ApiError(
                ErrorCode.PROVIDER_REQUEST_FAILED,
                "The translation provider returned an empty response.",
            )
        return content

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
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts).strip()
        raise ValueError("Unsupported chat completion content")
