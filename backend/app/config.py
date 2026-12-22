from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional, Tuple

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT_MODEL_NAME = "PP-DocLayout_plus-L"
DEFAULT_LAYOUT_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_LOCAL_MODEL_FILENAME = "translategemma-4b-it.Q4_K_M.gguf"
DEFAULT_LOCAL_MT_PROFILE = "translategemma"
VALID_MT_PROFILES = ("translategemma", "hy-mt", "generic")
VALID_OCR_BACKENDS = ("auto", "rapidocr", "paddleocr")


def _env_int(
    env: Mapping[str, str], name: str, default: int, minimum: Optional[int] = 1
) -> int:
    value = env.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if minimum is not None and parsed < minimum:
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


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = env.get(name)
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _env_csv(env: Mapping[str, str], name: str, default: str = "") -> Tuple[str, ...]:
    value = env.get(name, default)
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _resolve_optional_path(raw: str) -> Optional[Path]:
    cleaned = raw.strip()
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate


@lru_cache(maxsize=1)
def _detect_default_threads() -> Tuple[int, int]:
    total_cpus = os.cpu_count() or 4
    perf_cores = min(4, total_cpus)
    if hasattr(os, "uname") and os.uname().sysname == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).decode("utf-8", errors="ignore").strip()
            if out.isdigit() and int(out) >= 1:
                perf_cores = int(out)
        except Exception:
            pass
    batch_threads = max(perf_cores, min(8, total_cpus))
    return perf_cores, batch_threads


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
    local_model_path: Path
    local_mmproj_path: Optional[Path]
    local_mt_profile: str
    local_model_id: str
    llama_server_bin: str
    llama_server_host: str
    llama_server_port: int
    llama_server_url: str
    llama_ctx_size: int
    llama_gpu_layers: int
    llama_startup_timeout_seconds: float
    translation_timeout_seconds: float
    local_max_tokens: int
    enable_page_prefetch: bool
    default_target_language: str
    cors_origins: Tuple[str, ...]
    cors_origin_regex: Optional[str]
    llama_flash_attn: bool = True
    llama_kv_cache_type: str = "f16"
    llama_swa_full: bool = True
    llama_cache_reuse: int = 0
    llama_threads: int = 4
    llama_threads_batch: int = 8
    llama_parallel_slots: int = 6
    enable_parallel_chunking: bool = True
    ocr_backend: str = "auto"

    @property
    def llama_binary_resolved(self) -> Optional[str]:
        expanded = Path(self.llama_server_bin).expanduser()
        if expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)
        found = shutil.which(self.llama_server_bin)
        if found:
            return found
        if self.llama_server_bin == "llama-server":
            for fallback in (
                Path("/opt/homebrew/bin/llama-server"),
                Path("/usr/local/bin/llama-server"),
            ):
                if fallback.is_file() and os.access(fallback, os.X_OK):
                    return str(fallback)
        return None

    @property
    def translation_configured(self) -> bool:
        if self.llama_server_url:
            return True
        return self.local_model_path.is_file() and bool(self.llama_binary_resolved)

    @property
    def provider_configured(self) -> bool:
        return self.translation_configured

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

        raw_model_path = values.get(
            "LOCAL_MODEL_PATH", f"./models/{DEFAULT_LOCAL_MODEL_FILENAME}"
        ).strip()
        local_model_path = Path(raw_model_path).expanduser()
        if not local_model_path.is_absolute():
            local_model_path = (PROJECT_ROOT / local_model_path).resolve()

        profile = (
            values.get("LOCAL_MT_PROFILE", DEFAULT_LOCAL_MT_PROFILE).strip().lower()
            or DEFAULT_LOCAL_MT_PROFILE
        )
        if profile not in VALID_MT_PROFILES:
            raise ValueError(
                f"LOCAL_MT_PROFILE must be one of {', '.join(VALID_MT_PROFILES)}"
            )

        ocr_backend = values.get("OCR_BACKEND", "auto").strip().lower() or "auto"
        if ocr_backend not in VALID_OCR_BACKENDS:
            raise ValueError(
                f"OCR_BACKEND must be one of {', '.join(VALID_OCR_BACKENDS)}"
            )

        local_model_id = (
            values.get("LOCAL_MODEL_ID", "").strip() or local_model_path.stem
        )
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
            local_model_path=local_model_path,
            local_mmproj_path=_resolve_optional_path(
                values.get("LOCAL_MMPROJ_PATH", "")
            ),
            local_mt_profile=profile,
            local_model_id=local_model_id,
            llama_server_bin=values.get("LLAMA_SERVER_BIN", "llama-server").strip()
            or "llama-server",
            llama_server_host=values.get("LLAMA_SERVER_HOST", "127.0.0.1").strip()
            or "127.0.0.1",
            llama_server_port=_env_int(values, "LLAMA_SERVER_PORT", 18080),
            llama_server_url=values.get("LLAMA_SERVER_URL", "").strip().rstrip("/"),
            llama_ctx_size=_env_int(values, "LLAMA_CTX_SIZE", 12288, minimum=512),
            llama_gpu_layers=_env_int(
                values, "LLAMA_GPU_LAYERS", -1, minimum=-1
            ),
            llama_startup_timeout_seconds=_env_float(
                values, "LLAMA_STARTUP_TIMEOUT_SECONDS", 60.0, minimum=1.0
            ),
            translation_timeout_seconds=_env_float(
                values, "LOCAL_TRANSLATION_TIMEOUT_SECONDS", 60.0, minimum=1.0
            ),
            local_max_tokens=_env_int(values, "LOCAL_MAX_TOKENS", 1024, minimum=64),
            enable_page_prefetch=_env_bool(values, "ENABLE_PAGE_PREFETCH", True),
            default_target_language=values.get(
                "DEFAULT_TARGET_LANGUAGE", ""
            ).strip(),
            cors_origins=_env_csv(
                values,
                "CORS_ALLOW_ORIGINS",
                "http://localhost:4173,http://127.0.0.1:4173",
            ),
            cors_origin_regex=cors_origin_regex or None,
            llama_flash_attn=_env_bool(values, "LLAMA_FLASH_ATTN", True),
            llama_kv_cache_type=values.get("LLAMA_KV_CACHE_TYPE", "f16").strip(),
            llama_swa_full=_env_bool(values, "LLAMA_SWA_FULL", True),
            llama_cache_reuse=_env_int(
                values, "LLAMA_CACHE_REUSE", 0, minimum=0
            ),
            llama_threads=_env_int(
                values, "LLAMA_THREADS", _detect_default_threads()[0], minimum=1
            ),
            llama_threads_batch=_env_int(
                values, "LLAMA_THREADS_BATCH", _detect_default_threads()[1], minimum=1
            ),
            llama_parallel_slots=_env_int(
                values, "LLAMA_PARALLEL_SLOTS", 6, minimum=1
            ),
            enable_parallel_chunking=_env_bool(
                values, "ENABLE_PARALLEL_CHUNKING", True
            ),
            ocr_backend=ocr_backend,
        )
