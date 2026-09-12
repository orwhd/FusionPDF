from __future__ import annotations

from pathlib import Path

from app import config
from app.config import (
    DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD,
    DEFAULT_LAYOUT_MODEL_NAME,
    Settings,
)


def test_settings_load_dotenv(monkeypatch, tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("LLM_MODEL=from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    settings = Settings.from_env()

    assert settings.llm_model == "from-dotenv"


def test_layout_model_defaults() -> None:
    settings = Settings.from_env({})

    assert settings.layout_model_name == DEFAULT_LAYOUT_MODEL_NAME
    assert settings.layout_model_name == "PP-DocLayout_plus-L"
    assert settings.layout_confidence_threshold == DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD
    assert settings.layout_confidence_threshold == 0.6


def test_layout_model_can_select_picodet_with_env() -> None:
    settings = Settings.from_env(
        {
            "LAYOUT_MODEL_NAME": "PicoDet-S_layout_17cls",
            "LAYOUT_CONFIDENCE_THRESHOLD": "0.4",
        }
    )

    assert settings.layout_model_name == "PicoDet-S_layout_17cls"
    assert settings.layout_confidence_threshold == 0.4
