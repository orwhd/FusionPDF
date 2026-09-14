from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _benchmark_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "translation_path_benchmark.py"
    spec = importlib.util.spec_from_file_location("translation_path_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_benchmark_uses_environment_secret_and_rejects_cli_key() -> None:
    module = _benchmark_module()

    assert module.PROVIDER_API_KEY_ENV == "FUSIONPDF_PROVIDER_API_KEY"
    assert module._provider_api_key(
        module.PROVIDER_API_KEY_ENV,
        {"FUSIONPDF_PROVIDER_API_KEY": "secret-value"},
    ) == "secret-value"

    parser = module._build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--pdf",
                "paper.pdf",
                "--output",
                "result.json",
                "--provider-api-key",
                "must-not-be-accepted",
            ]
        )


def test_benchmark_error_message_redacts_provider_key() -> None:
    module = _benchmark_module()
    message = module._sanitize_error_message(
        RuntimeError("request failed with secret-value"),
        ["secret-value"],
    )

    assert message == "request failed with [REDACTED]"
