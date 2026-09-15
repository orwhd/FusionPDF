from __future__ import annotations

from fastapi.testclient import TestClient

from app.errors import ApiError, ErrorCode


def ensure_document(client: TestClient, pdf_bytes: bytes) -> str:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 201
    return response.json()["document_id"]


def test_health(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "version": "0.1.0",
        "layout_backend": "paddleocr",
        "translation_configured": False,
    }


def test_document_layout_and_translation_flow(
    client: TestClient, pdf_bytes: bytes
) -> None:
    document_id = ensure_document(client, pdf_bytes)

    layout_response = client.post(
        f"/api/v1/documents/{document_id}/text-blocks",
        json={"pages": [1]},
    )
    assert layout_response.status_code == 200
    blocks = layout_response.json()["blocks"]
    assert len(blocks) == 1
    assert blocks[0]["label"] == "text"
    assert blocks[0]["page"] == 1

    provider_response = client.post(
        "/api/v1/providers/test",
        json={
            "provider": {
                "base_url": "https://example.com/v1",
                "api_key": "secret",
                "model": "vision-model",
            }
        },
    )
    assert provider_response.status_code == 200
    assert provider_response.json() == {
        "ok": True,
        "model": "vision-model",
        "message": "OK",
        "supports_reasoning": False,
        "supports_reasoning_effort": False,
        "reasoning_effort_values": [],
    }

    translation_response = client.post(
        f"/api/v1/documents/{document_id}/translations",
        json={
            "block_ids": [blocks[0]["block_id"]],
            "target_language": "Simplified Chinese",
            "provider": {
                "base_url": "https://example.com/v1",
                "api_key": "secret",
                "model": "vision-model",
            },
        },
    )
    assert translation_response.status_code == 200
    assert translation_response.json()["translations"] == [
        {
            "block_id": blocks[0]["block_id"],
            "text": "Simplified Chinese: translated",
        }
    ]


def test_invalid_page_returns_contract_error(client: TestClient, pdf_bytes: bytes) -> None:
    document_id = ensure_document(client, pdf_bytes)
    response = client.post(
        f"/api/v1/documents/{document_id}/text-blocks",
        json={"pages": [2]},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_page"


def test_rejects_non_pdf(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file"


def test_request_validation_uses_contract_error(client: TestClient) -> None:
    response = client.post("/api/v1/documents", data={})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert response.json()["error"]["details"]


def test_layout_model_unavailable_is_contract_error(
    client: TestClient, pdf_bytes: bytes, monkeypatch
) -> None:
    document_id = ensure_document(client, pdf_bytes)

    class FailingLayoutService:
        def analyze(self, *args, **kwargs):
            raise ApiError(
                ErrorCode.LAYOUT_MODEL_UNAVAILABLE,
                "Paddle layout model could not be initialized.",
            )

    monkeypatch.setattr(client.app.state.services, "layout", FailingLayoutService())

    response = client.post(
        f"/api/v1/documents/{document_id}/text-blocks",
        json={"pages": [1]},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "layout_model_unavailable"
