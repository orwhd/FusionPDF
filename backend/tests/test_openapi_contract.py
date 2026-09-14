from __future__ import annotations

from pathlib import Path

import yaml


def test_streaming_contract_is_versioned_and_v1_json_remains_default() -> None:
    contract_path = Path(__file__).resolve().parents[2] / "contracts" / "openapi.yaml"
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))

    v1_response = contract["paths"][
        "/api/v1/documents/{document_id}/translations"
    ]["post"]["responses"]["200"]
    assert "application/json" in v1_response["content"]
    assert "text/event-stream" not in v1_response["content"]

    stream_operation = contract["paths"][
        "/api/v2/documents/{document_id}/translations/stream"
    ]["post"]
    assert stream_operation["x-experimental"] is True
    assert stream_operation["x-default-enabled"] is False
    assert "text/event-stream" in stream_operation["responses"]["200"]["content"]

    for schema_name in (
        "StreamStartEvent",
        "StreamDeltaEvent",
        "StreamDoneEvent",
        "StreamErrorEvent",
    ):
        schema = contract["components"]["schemas"][schema_name]
        assert "api_key" not in schema.get("properties", {})
