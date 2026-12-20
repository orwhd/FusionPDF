#!/usr/bin/env python3
"""Download and configure a local GGUF translation model for FusionPDF."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = BACKEND_ROOT / "models"
ENV_PATH = BACKEND_ROOT / ".env"


@dataclass(frozen=True)
class ModelPreset:
    profile: str
    model_id: str
    repo_id: str
    filename: str
    description: str


PRESETS = {
    "translategemma": ModelPreset(
        profile="translategemma",
        model_id="translategemma-4b-it-q4_k_m",
        repo_id="mradermacher/translategemma-4b-it-GGUF",
        filename="translategemma-4b-it.Q4_K_M.gguf",
        description="Google TranslateGemma 4B Q4_K_M (~2.5 GB, 55 languages)",
    ),
    "hy-mt": ModelPreset(
        profile="hy-mt",
        model_id="hy-mt3-1.8b-q4_k_m",
        repo_id="tencent/Hy-MT3-1.8B-GGUF",
        filename="Hy-MT3-1.8B-Q4_K_M.gguf",
        description="Tencent Hy-MT3 1.8B Q4_K_M (~1.26 GiB, 102 languages)",
    ),
}


def download_with_resume(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_suffix(destination.suffix + ".part")
    existing_bytes = partial_path.stat().st_size if partial_path.is_file() else 0

    headers = {"User-Agent": "FusionPDF-Model-Setup/0.2"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        status = getattr(response, "status", 200)
        mode = "ab" if status == 206 and existing_bytes > 0 else "wb"
        if mode == "wb":
            existing_bytes = 0

        content_length = response.headers.get("Content-Length")
        total_bytes = (
            existing_bytes + int(content_length)
            if content_length and content_length.isdigit()
            else None
        )

        downloaded = existing_bytes
        chunk_size = 1024 * 1024
        with partial_path.open(mode) as handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = (downloaded / total_bytes) * 100
                    sys.stdout.write(
                        f"\rDownloading {destination.name}: {downloaded / (1024**2):.1f} / {total_bytes / (1024**2):.1f} MiB ({pct:.1f}%)"
                    )
                else:
                    sys.stdout.write(
                        f"\rDownloading {destination.name}: {downloaded / (1024**2):.1f} MiB"
                    )
                sys.stdout.flush()

    sys.stdout.write("\n")
    partial_path.replace(destination)


def update_env_file(preset: ModelPreset, model_path: Path) -> None:
    relative_path = f"./models/{model_path.name}"
    updates = {
        "LOCAL_MODEL_PATH": relative_path,
        "LOCAL_MT_PROFILE": preset.profile,
        "LOCAL_MODEL_ID": preset.model_id,
    }

    if not ENV_PATH.is_file():
        example = BACKEND_ROOT / ".env.example"
        if example.is_file():
            shutil.copyfile(example, ENV_PATH)
        else:
            ENV_PATH.write_text("", encoding="utf-8")

    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    seen = set()
    new_lines = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in updates:
            new_lines.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            new_lines.append(line)

    for key, value in updates.items():
        if key not in seen:
            new_lines.append(f"{key}={value}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="hy-mt",
        help="Model preset to download and configure (default: hy-mt)",
    )
    parser.add_argument(
        "--custom-model",
        default="",
        help="Path to a local GGUF file (e.g. a fine-tuned HY-MT GGUF) to copy/configure into backend/models/",
    )
    parser.add_argument(
        "--hf-endpoint",
        default="https://huggingface.co",
        help="Hugging Face Hub base URL (can be overridden with a mirror URL)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check llama-server binary and local model presence without downloading",
    )
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    llama_bin = shutil.which("llama-server")

    if args.custom_model:
        src = Path(args.custom_model).expanduser().resolve()
        if not src.is_file():
            print(f"ERROR: custom model file not found: {src}", file=sys.stderr)
            return 1
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        destination = MODELS_DIR / src.name
        if src != destination.resolve():
            print(f"Copying custom model to {destination} ...")
            shutil.copy2(src, destination)
        custom_preset = ModelPreset(
            profile=preset.profile,
            model_id=destination.stem.lower(),
            repo_id="local",
            filename=destination.name,
            description=f"Local custom GGUF ({destination.name})",
        )
        update_env_file(custom_preset, destination)
        print(f"Configured {ENV_PATH} for local GGUF: {destination.name} (profile={custom_preset.profile}).")
        if not llama_bin:
            print("Next step: install llama.cpp (`brew install llama.cpp`) before starting uvicorn.")
        return 0

    destination = MODELS_DIR / preset.filename

    print(f"Target preset : {preset.description}")
    print(f"Model path    : {destination}")
    print(f"llama-server  : {llama_bin or 'NOT FOUND (install via: brew install llama.cpp)'}")

    if args.check_only:
        return 0 if (llama_bin and destination.is_file()) else 1

    if destination.is_file() and destination.stat().st_size > 10 * 1024 * 1024:
        print(f"Model already present ({destination.stat().st_size / (1024**3):.2f} GiB).")
    else:
        base = args.hf_endpoint.rstrip("/")
        url = f"{base}/{preset.repo_id}/resolve/main/{preset.filename}"
        print(f"Fetching from : {url}")
        download_with_resume(url, destination)

    update_env_file(preset, destination)
    print(f"Updated {ENV_PATH} for preset '{preset.profile}'.")
    if not llama_bin:
        print("Next step: install llama.cpp (`brew install llama.cpp`) before starting uvicorn.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
