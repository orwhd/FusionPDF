from __future__ import annotations

from pathlib import Path

import pytest

from app import config
from app.config import (
    DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD,
    DEFAULT_LAYOUT_MODEL_NAME,
    Settings,
)


def test_settings_load_dotenv(monkeypatch, tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "LOCAL_MT_PROFILE=hy-mt\nLOCAL_MODEL_ID=hy-mt2-custom\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("LOCAL_MT_PROFILE", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_ID", raising=False)

    settings = Settings.from_env()

    assert settings.local_mt_profile == "hy-mt"
    assert settings.local_model_id == "hy-mt2-custom"


def test_layout_and_local_engine_defaults() -> None:
    settings = Settings.from_env({})

    assert settings.layout_model_name == DEFAULT_LAYOUT_MODEL_NAME
    assert settings.layout_model_name == "PP-DocLayout_plus-L"
    assert settings.layout_confidence_threshold == DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD
    assert settings.local_mt_profile == "translategemma"
    assert settings.enable_page_prefetch is True
    assert settings.llama_gpu_layers == -1


def test_translation_configured_reflects_local_model_or_url(tmp_path: Path) -> None:
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    fake_model = tmp_path / "model.gguf"

    unconfigured = Settings.from_env(
        {
            "LLAMA_SERVER_BIN": str(fake_bin),
            "LOCAL_MODEL_PATH": str(fake_model),
        }
    )
    assert unconfigured.translation_configured is False

    fake_model.write_bytes(b"GGUF")
    configured = Settings.from_env(
        {
            "LLAMA_SERVER_BIN": str(fake_bin),
            "LOCAL_MODEL_PATH": str(fake_model),
        }
    )
    assert configured.translation_configured is True

    via_url = Settings.from_env({"LLAMA_SERVER_URL": "http://127.0.0.1:18080"})
    assert via_url.translation_configured is True


def test_invalid_mt_profile_raises() -> None:
    with pytest.raises(ValueError):
        Settings.from_env({"LOCAL_MT_PROFILE": "unknown-profile"})
