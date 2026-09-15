from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Tuple

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT_MODEL_NAME = "PP-DocLayout_plus-L"
DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD = 0.6


def _env_int(
    env: Mapping[str, str], name: str, default: int, minimum: int = 1
) -> int:
    value = env.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return parsed


def _env_float(
    env: Mapping[str, str], name: str, default: float, minimum: float = 0.0
) -> float:
    value = env.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return parsed


def _env_csv(env: Mapping[str, str], name: str, default: str = "") -> Tuple[str, ...]:
    value = env.get(name, default)
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    data_dir: Path
    session_ttl_seconds: int
    cleanup_interval_seconds: int
    max_upload_bytes: int
    layout_model_name: str
    layout_confidence_threshold: float
    layout_device: str
    layout_box_padding: float
    crop_zoom: float
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_seconds: float
    llm_max_tokens: int
    llm_retry_max_tokens: int
    llm_max_concurrency: int
    cors_origins: Tuple[str, ...]
    cors_origin_regex: Optional[str]

    @property
    def provider_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        if env is None:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
            values = dict(os.environ)
        else:
            values = dict(env)

        configured_data_dir = values.get("BACKEND_DATA_DIR", "./data")
        data_dir = Path(configured_data_dir).expanduser()
        if not data_dir.is_absolute():
            data_dir = (PROJECT_ROOT / data_dir).resolve()

        max_upload_mb = _env_int(values, "MAX_UPLOAD_MB", 50)
        cors_origin_regex = values.get(
            "CORS_ALLOW_ORIGIN_REGEX", r"chrome-extension://[a-p]{32}"
        ).strip()

        return cls(
            app_name="FusionPDF API",
            app_version="0.1.0",
            data_dir=data_dir,
            session_ttl_seconds=_env_int(values, "SESSION_TTL_SECONDS", 1800),
            cleanup_interval_seconds=_env_int(
                values, "CLEANUP_INTERVAL_SECONDS", 60
            ),
            max_upload_bytes=max_upload_mb * 1024 * 1024,
            layout_model_name=values.get(
                "LAYOUT_MODEL_NAME", DEFAULT_LAYOUT_MODEL_NAME
            ),
            layout_confidence_threshold=_env_float(
                values,
                "LAYOUT_CONFIDENCE_THRESHOLD",
                DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD,
            ),
            layout_device=values.get("LAYOUT_DEVICE", "cpu"),
            layout_box_padding=_env_float(values, "LAYOUT_BOX_PADDING", 2.0),
            crop_zoom=_env_float(values, "CROP_ZOOM", 2.0, minimum=0.1),
            llm_base_url=values.get("LLM_BASE_URL", "").strip(),
            llm_api_key=values.get("LLM_API_KEY", "").strip(),
            llm_model=values.get("LLM_MODEL", "").strip(),
            llm_timeout_seconds=_env_float(values, "LLM_TIMEOUT_SECONDS", 90.0),
            llm_max_tokens=_env_int(values, "LLM_MAX_TOKENS", 2048),
            llm_retry_max_tokens=_env_int(values, "LLM_RETRY_MAX_TOKENS", 4096),
            llm_max_concurrency=_env_int(values, "LLM_MAX_CONCURRENCY", 3),
            cors_origins=_env_csv(
                values, "CORS_ALLOW_ORIGINS", "http://localhost:4173"
            ),
            cors_origin_regex=cors_origin_regex or None,
        )
