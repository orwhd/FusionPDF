from __future__ import annotations

import asyncio
import io
import json
import logging
from pathlib import Path

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.main import create_app
from app.schemas import ProviderConfig
from app.services.documents import DocumentStore, StoredBlock
from app.services.layout import LayoutBlock
from app.services.translation import ProviderSettings, TranslationService


def _create_document(store: DocumentStore, pdf_bytes: bytes) -> str:
    upload = UploadFile(filename="paper.pdf", file=io.BytesIO(pdf_bytes))
    metadata = asyncio.run(store.create_from_upload(upload))
    document_dir = store.document_dir(metadata.document_id)
    crop_filename = "block.png"
    (document_dir / crop_filename).write_bytes(b"png")
    store.replace_blocks_for_pages(
        metadata.document_id,
        [1],
        [
            StoredBlock(
                block_id="00000000-0000-4000-8000-000000000001",
                page=1,
                label="text",
                bbox=[20, 30, 200, 80],
                confidence=0.99,
                crop_filename=crop_filename,
            )
        ],
    )
    return metadata.document_id


def test_translation_prompt_and_response_preserve_line_breaks() -> None:
    messages = TranslationService._translation_messages(
        "image-data", "Simplified Chinese", "English"
    )
    system_prompt = messages[0]["content"].lower()

    assert "line breaks" in system_prompt
    assert "paragraph separation" in system_prompt
    assert "bullet/list structure" in system_prompt
    assert "newline characters" in system_prompt

    content = TranslationService._extract_content(
        {
            "choices": [
                {
                    "message": {
                        "content": "第一行\n• 第二条\n\n第二段"
                    }
                }
            ]
        }
    )
    assert content == "第一行\n• 第二条\n\n第二段"


def test_provider_reasoning_capabilities_are_explicit(tmp_path: Path) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    service = TranslationService(settings, DocumentStore(settings))

    deepseek = service._capabilities_for_provider(
        "https://api.deepseek.com", "deepseek-flash"
    )
    unknown = service._capabilities_for_provider(
        "https://example.com/v1", "vision-model"
    )

    assert deepseek.supports_reasoning is True
    assert deepseek.supports_reasoning_effort is True
    assert deepseek.reasoning_effort_values == ("low", "high", "max")
    assert unknown.supports_reasoning is False
    assert unknown.supports_reasoning_effort is False
    assert unknown.reasoning_effort_values == ()


def test_deepseek_reasoning_payload_and_budget(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "LLM_MAX_TOKENS": "2048",
            "LLM_RETRY_MAX_TOKENS": "4096",
        }
    )
    service = TranslationService(settings, DocumentStore(settings))
    provider = service._resolve_provider(
        ProviderConfig(
            base_url="https://api.deepseek.com",
            api_key="secret-key",
            model="deepseek-flash",
            reasoning_enabled=True,
            reasoning_effort="high",
        )
    )
    payload = service._provider_payload(
        provider,
        [{"role": "user", "content": "test"}],
        service._request_max_tokens(provider),
        stream=False,
    )

    assert provider.reasoning_enabled is True
    assert provider.reasoning_effort == "high"
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "high"
    assert payload["max_tokens"] == 8192
    assert service._retry_max_tokens(provider) == 16384


@pytest.mark.parametrize(
    "target_language",
    ["Japanese", "Simplified Chinese", "Arabic", "Russian"],
)
def test_multilingual_long_paragraphs_use_reasoning_budget(
    tmp_path: Path, target_language: str
) -> None:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "LLM_MAX_TOKENS": "2048",
            "LLM_RETRY_MAX_TOKENS": "4096",
        }
    )
    service = TranslationService(settings, DocumentStore(settings))
    provider = service._resolve_provider(
        ProviderConfig(
            base_url="https://api.deepseek.com",
            api_key="secret-key",
            model="deepseek-flash",
            reasoning_enabled=True,
            reasoning_effort="low",
        )
    )
    long_text = f"long-{target_language}-translation-" * 200
    content = TranslationService._extract_content(
        {
            "choices": [
                {
                    "message": {"content": long_text},
                    "finish_reason": "stop",
                }
            ]
        }
    )

    assert content == long_text
    assert service._request_max_tokens(provider) == 8192
    assert service._retry_max_tokens(provider) == 16384


def test_non_reasoning_provider_omits_reasoning_fields(tmp_path: Path) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    service = TranslationService(settings, DocumentStore(settings))
    provider = service._resolve_provider(
        ProviderConfig(
            base_url="https://example.com/v1",
            api_key="secret-key",
            model="vision-model",
            reasoning_enabled=True,
            reasoning_effort="high",
        )
    )
    payload = service._provider_payload(
        provider,
        [{"role": "user", "content": "test"}],
        service._request_max_tokens(provider),
        stream=False,
    )

    assert provider.reasoning_enabled is False
    assert "thinking" not in payload
    assert "reasoning_effort" not in payload
    assert payload["max_tokens"] == settings.llm_max_tokens


def test_reasoning_cache_isolation_for_four_combinations(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    store = DocumentStore(settings)
    document_id = _create_document(store, pdf_bytes)
    service = TranslationService(settings, store)
    calls = 0

    async def fake_translation(provider, messages):
        nonlocal calls
        calls += 1
        return f"translated-{calls}"

    service._perform_translation = fake_translation
    combinations = (
        (False, "low"),
        (False, "high"),
        (True, "low"),
        (True, "high"),
    )

    async def scenario() -> None:
        for enabled, effort in combinations:
            await service.translate_blocks(
                document_id,
                ["00000000-0000-4000-8000-000000000001"],
                "Japanese",
                "auto",
                ProviderConfig(
                    base_url="https://api.deepseek.com",
                    api_key="secret-key",
                    model="deepseek-flash",
                    reasoning_enabled=enabled,
                    reasoning_effort=effort,
                ),
            )

    asyncio.run(scenario())

    assert calls == 4
    assert len(service._cache) == 4


def test_extract_content_handles_strings_arrays_and_reasoning_only() -> None:
    assert TranslationService._extract_content(
        {"choices": [{"message": {"content": "translated"}, "finish_reason": "stop"}]}
    ) == "translated"
    assert TranslationService._extract_content(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "第一行\n"},
                            {"type": "text", "text": "第二行"},
                        ]
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    ) == "第一行\n第二行"

    with pytest.raises(ApiError) as truncated:
        TranslationService._extract_content(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "reasoning_content": "not the final translation",
                        },
                        "finish_reason": "length",
                    }
                ]
            }
        )
    assert truncated.value.code == ErrorCode.PROVIDER_OUTPUT_TRUNCATED

    with pytest.raises(ApiError) as empty:
        TranslationService._extract_content(
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "hidden"},
                        "finish_reason": "length",
                    }
                ]
            }
        )
    assert empty.value.code == ErrorCode.PROVIDER_OUTPUT_TRUNCATED


def test_provider_truncation_retries_with_larger_token_budget(
    tmp_path: Path, pdf_bytes: bytes, caplog
) -> None:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "LLM_MAX_TOKENS": "2048",
            "LLM_RETRY_MAX_TOKENS": "4096",
        }
    )
    service = TranslationService(settings, DocumentStore(settings))
    token_limits = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        token_limits.append(payload["max_tokens"])
        if len(token_limits) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "reasoning_content": "private reasoning",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2048},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "長い日本語の翻訳結果です。"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            },
        )

    provider = ProviderSettings(
        base_url="https://example.com/v1",
        api_key="secret-key",
        model="deepseek-chat",
        timeout_seconds=30,
        reasoning_enabled=False,
        reasoning_effort="low",
    )

    async def scenario() -> str:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            return await service._chat_completion(client, provider, [{"role": "user", "content": "test"}])

    with caplog.at_level(logging.INFO, logger="app.services.translation"):
        result = asyncio.run(scenario())

    assert result == "長い日本語の翻訳結果です。"
    assert token_limits == [2048, 4096]
    assert "secret-key" not in caplog.text
    assert "private reasoning" not in caplog.text
    assert "finish_reason=length" in caplog.text
    assert "has_reasoning_content=True" in caplog.text


def test_truncation_retry_failure_does_not_cache(
    tmp_path: Path, pdf_bytes: bytes, monkeypatch
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    store = DocumentStore(settings)
    document_id = _create_document(store, pdf_bytes)
    service = TranslationService(settings, store)

    async def fail_translation(provider, messages):
        raise ApiError(
            ErrorCode.PROVIDER_OUTPUT_TRUNCATED,
            "The Provider output was truncated after retry.",
        )

    monkeypatch.setattr(service, "_perform_translation", fail_translation)

    with pytest.raises(ApiError) as error:
        asyncio.run(
            service.translate_blocks(
                document_id,
                ["00000000-0000-4000-8000-000000000001"],
                "Japanese",
                "auto",
                ProviderConfig(
                    base_url="https://example.com/v1",
                    api_key="secret-key",
                    model="deepseek-chat",
                ),
            )
        )

    assert error.value.code == ErrorCode.PROVIDER_OUTPUT_TRUNCATED
    assert service._cache == {}
    assert "secret-key" not in str(error.value)


def test_translation_cache_deduplicates_and_invalidates(tmp_path: Path, pdf_bytes: bytes) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    store = DocumentStore(settings)
    document_id = _create_document(store, pdf_bytes)
    service = TranslationService(settings, store)
    calls = 0

    async def fake_perform_translation(provider, messages):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return f"translation-{calls}"

    service._perform_translation = fake_perform_translation
    first_provider = ProviderConfig(
        base_url="https://example.com/v1",
        api_key="first-secret",
        model="vision-model",
    )
    same_provider_different_key = ProviderConfig(
        base_url="https://example.com/v1",
        api_key="second-secret",
        model="vision-model",
    )

    async def scenario():
        first, second = await asyncio.gather(
            service.translate_blocks(
                document_id,
                ["00000000-0000-4000-8000-000000000001"],
                "Simplified Chinese",
                "auto",
                first_provider,
            ),
            service.translate_blocks(
                document_id,
                ["00000000-0000-4000-8000-000000000001"],
                "Simplified Chinese",
                "auto",
                same_provider_different_key,
            ),
        )
        assert first[0].text == second[0].text
        assert calls == 1

        cached = await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Simplified Chinese",
            "auto",
            same_provider_different_key,
        )
        assert cached[0].text == first[0].text
        assert calls == 1

        await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Japanese",
            "auto",
            first_provider,
        )
        assert calls == 2

        await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Japanese",
            "auto",
            ProviderConfig(
                base_url="https://example.com/v1",
                api_key="first-secret",
                model="another-model",
            ),
        )
        assert calls == 3

        service.invalidate_document(document_id)
        await service.translate_blocks(
            document_id,
            ["00000000-0000-4000-8000-000000000001"],
            "Simplified Chinese",
            "auto",
            first_provider,
        )
        assert calls == 4
        assert all("secret" not in repr(key) for key in service._cache)

    asyncio.run(scenario())


class _FakeLayoutService:
    def analyze(self, document_id, pdf_path, page_numbers, output_dir):
        crop = output_dir / "cached-block.png"
        crop.write_bytes(b"png")
        return [
            LayoutBlock(
                block_id="00000000-0000-4000-8000-000000000001",
                page=1,
                label="text",
                bbox=(20, 30, 200, 80),
                confidence=0.99,
                crop_filename=crop.name,
            )
        ]


def test_relayout_invalidates_document_cache(tmp_path: Path, pdf_bytes: bytes) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    translation_service = app.state.services.translation
    calls = 0

    async def fake_perform_translation(provider, messages):
        nonlocal calls
        calls += 1
        return f"translation-{calls}"

    translation_service._perform_translation = fake_perform_translation
    provider = {
        "base_url": "https://example.com/v1",
        "api_key": "secret",
        "model": "vision-model",
    }

    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/documents",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        document_id = upload.json()["document_id"]
        block_id = "00000000-0000-4000-8000-000000000001"
        payload = {
            "block_ids": [block_id],
            "target_language": "Simplified Chinese",
            "source_language": "auto",
            "provider": provider,
        }

        client.post(f"/api/v1/documents/{document_id}/text-blocks", json={"pages": [1]})
        client.post(f"/api/v1/documents/{document_id}/translations", json=payload)
        client.post(f"/api/v1/documents/{document_id}/translations", json=payload)
        assert calls == 1

        client.post(f"/api/v1/documents/{document_id}/text-blocks", json={"pages": [1]})
        client.post(f"/api/v1/documents/{document_id}/translations", json=payload)
        assert calls == 2


def _install_mock_provider(service, handler):
    async def perform_translation(provider, messages):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            return await service._chat_completion(client, provider, messages)

    service._perform_translation = perform_translation


def _prepare_document(client: TestClient, pdf_bytes: bytes) -> str:
    upload = client.post(
        "/api/v1/documents",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document_id = upload.json()["document_id"]
    client.post(
        f"/api/v1/documents/{document_id}/text-blocks",
        json={"pages": [1]},
    )
    return document_id


def test_provider_test_returns_reasoning_capabilities(
    tmp_path: Path, monkeypatch
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    service = app.state.services.translation

    async def fake_chat_completion(client, provider, messages):
        return "OK"

    monkeypatch.setattr(service, "_chat_completion", fake_chat_completion)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/providers/test",
            json={
                "provider": {
                    "base_url": "https://api.deepseek.com",
                    "api_key": "secret-key",
                    "model": "deepseek-flash",
                    "reasoning_enabled": True,
                    "reasoning_effort": "high",
                }
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "model": "deepseek-flash",
        "message": "OK",
        "supports_reasoning": True,
        "supports_reasoning_effort": True,
        "reasoning_effort_values": ["low", "high", "max"],
    }
    assert "secret-key" not in response.text


def test_v1_translation_retries_truncated_reasoning_response(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    service = app.state.services.translation
    token_limits = []

    def handler(request: httpx.Request) -> httpx.Response:
        token_limits.append(json.loads(request.content)["max_tokens"])
        if len(token_limits) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "reasoning_content": "internal reasoning",
                            },
                            "finish_reason": "length",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "長い日本語の翻訳結果です。"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    _install_mock_provider(service, handler)
    provider = {
        "base_url": "https://api.deepseek.com",
        "api_key": "secret-key",
        "model": "deepseek-chat",
    }

    with TestClient(app) as client:
        document_id = _prepare_document(client, pdf_bytes)
        response = client.post(
            f"/api/v1/documents/{document_id}/translations",
            json={
                "block_ids": ["00000000-0000-4000-8000-000000000001"],
                "target_language": "Japanese",
                "provider": provider,
            },
        )

    assert response.status_code == 200
    assert response.json()["translations"][0]["text"] == "長い日本語の翻訳結果です。"
    assert token_limits == [2048, 4096]
    assert "secret-key" not in response.text


def test_v1_translation_retry_failure_returns_explicit_error(
    tmp_path: Path, pdf_bytes: bytes
) -> None:
    settings = Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    app = create_app(settings=settings, layout_service=_FakeLayoutService())
    service = app.state.services.translation

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "internal reasoning",
                        },
                        "finish_reason": "length",
                    }
                ]
            },
        )

    _install_mock_provider(service, handler)

    with TestClient(app) as client:
        document_id = _prepare_document(client, pdf_bytes)
        response = client.post(
            f"/api/v1/documents/{document_id}/translations",
            json={
                "block_ids": ["00000000-0000-4000-8000-000000000001"],
                "target_language": "Japanese",
                "provider": {
                    "base_url": "https://api.deepseek.com",
                    "api_key": "secret-key",
                    "model": "deepseek-chat",
                },
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_output_truncated"
    assert "secret-key" not in response.text
    assert service._cache == {}
