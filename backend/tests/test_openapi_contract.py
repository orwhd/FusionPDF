from __future__ import annotations

from pathlib import Path

import yaml

from app.config import Settings
from app.main import create_app


def test_streaming_contract_is_isolated_from_stable_openapi() -> None:
    contract_path = Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml"
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))

    v1_response = contract["paths"][
        "/api/v1/documents/{document_id}/translations"
    ]["post"]["responses"]["200"]
    assert "application/json" in v1_response["content"]
    assert "text/event-stream" not in v1_response["content"]
    assert "/api/v2/documents/{document_id}/translations/stream" not in contract["paths"]

    experimental_path = (
        Path(__file__).resolve().parents[2]
        / "contracts"
        / "experimental"
        / "streaming-openapi.yaml"
    )
    experimental = yaml.safe_load(experimental_path.read_text(encoding="utf-8"))
    stream_operation = experimental["paths"][
        "/api/v2/documents/{document_id}/translations/stream"
    ]["post"]
    assert stream_operation["x-experimental"] is True
    assert stream_operation["x-default-enabled"] is False
    assert stream_operation["x-implemented"] is True
    assert "text/event-stream" in stream_operation["responses"]["200"]["content"]

    for schema_name in (
        "StreamStartEvent",
        "StreamDeltaEvent",
        "StreamDoneEvent",
        "StreamErrorEvent",
    ):
        schema = experimental["components"]["schemas"][schema_name]
        assert "api_key" not in schema.get("properties", {})


def test_runtime_paths_match_stable_contract(tmp_path: Path) -> None:
    contract_path = Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml"
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    app = create_app(
        Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    )

    assert set(app.openapi()["paths"]) == set(contract["paths"])
    error_codes = contract["components"]["schemas"]["ErrorResponse"]["properties"][
        "error"
    ]["properties"]["code"]["enum"]
    assert {
        "provider_output_truncated",
        "provider_empty_content",
        "provider_invalid_response",
    }.issubset(error_codes)

    provider_config = contract["components"]["schemas"]["ProviderConfig"]
    assert provider_config["properties"]["reasoning_enabled"]["default"] is False
    assert provider_config["properties"]["reasoning_effort"] == {
        "type": "string",
        "enum": ["low", "high", "max"],
        "default": "low",
    }
    provider_test = contract["components"]["schemas"]["ProviderTestResponse"]
    assert {
        "supports_reasoning",
        "supports_reasoning_effort",
        "reasoning_effort_values",
    }.issubset(provider_test["properties"])

    experimental_path = (
        Path(__file__).resolve().parents[2]
        / "contracts"
        / "experimental"
        / "streaming-openapi.yaml"
    )
    experimental = yaml.safe_load(experimental_path.read_text(encoding="utf-8"))
    experimental_provider = experimental["components"]["schemas"]["ProviderConfig"]
    assert experimental_provider["properties"]["reasoning_enabled"]["default"] is False
    assert experimental_provider["properties"]["reasoning_effort"]["default"] == "low"
