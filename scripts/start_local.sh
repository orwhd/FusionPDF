#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
VENV_DIR="$BACKEND_DIR/.venv"

PRESET="hy-mt"
PORT="18100"
HOST="127.0.0.1"
WITH_PDF_OCR=0
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
CUSTOM_MODEL=""

usage() {
  cat <<'EOF'
Usage: ./scripts/start_local.sh [options]

Starts the local-first FusionPDF translation backend on 127.0.0.1:18100.
Automatically creates backend/.venv, installs lightweight dependencies,
downloads the default Hy-MT3 1.8B GGUF model if missing, and launches uvicorn.

Options:
  --with-pdf-ocr          Also install PaddleOCR for local PDF layout & scanned-PDF OCR (~900 MB)
  --preset <name>         Model preset: hy-mt (default, 1.26 GiB) or translategemma (2.5 GiB)
  --custom-model <path>   Configure and use a local GGUF file instead of downloading
  --hf-endpoint <url>     Hugging Face mirror URL (e.g. https://hf-mirror.com)
  --port <port>           Backend port (default: 18100, matches Chrome extension)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-pdf-ocr)
      WITH_PDF_OCR=1
      shift
      ;;
    --preset)
      PRESET="${2:-}"
      shift 2
      ;;
    --custom-model)
      CUSTOM_MODEL="${2:-}"
      shift 2
      ;;
    --hf-endpoint)
      HF_ENDPOINT="${2:-}"
      shift 2
      ;;
    --port)
      PORT="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if ! command -v llama-server >/dev/null 2>&1; then
  cat >&2 <<'EOF'
[FusionPDF] Error: 'llama-server' (from llama.cpp) was not found in PATH.

Install llama.cpp first:
  - macOS (Apple Silicon / Intel): brew install llama.cpp
  - Linux / Windows: https://github.com/ggml-org/llama.cpp/releases

Then re-run: ./scripts/start_local.sh
EOF
  exit 1
fi

cd "$BACKEND_DIR"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[FusionPDF] Creating Python virtual environment in backend/.venv ..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m venv "$VENV_DIR"
  else
    echo "[FusionPDF] Error: python3 or uv is required." >&2
    exit 1
  fi
fi

PYTHON_BIN="$VENV_DIR/bin/python"
INSTALL_SPEC="."
if [[ "$WITH_PDF_OCR" -eq 1 ]]; then
  INSTALL_SPEC=".[pdf-ocr]"
fi

NEED_INSTALL=0
if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, httpx, fitz" >/dev/null 2>&1; then
  NEED_INSTALL=1
fi
if [[ "$WITH_PDF_OCR" -eq 1 ]] && ! "$PYTHON_BIN" -c "import paddleocr" >/dev/null 2>&1; then
  NEED_INSTALL=1
fi

if [[ "$NEED_INSTALL" -eq 1 ]]; then
  echo "[FusionPDF] Installing backend dependencies ($INSTALL_SPEC) ..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON_BIN" -e "$INSTALL_SPEC"
  else
    "$PYTHON_BIN" -m pip install --upgrade pip >/dev/null
    "$PYTHON_BIN" -m pip install -e "$INSTALL_SPEC"
  fi
fi

if [[ -n "$CUSTOM_MODEL" ]]; then
  "$PYTHON_BIN" scripts/setup_local_model.py --preset "$PRESET" --custom-model "$CUSTOM_MODEL"
else
  MODEL_READY=0
  if [[ -f "$BACKEND_DIR/.env" ]]; then
    CONFIGURED_PATH="$(grep -E '^LOCAL_MODEL_PATH=' "$BACKEND_DIR/.env" | tail -n 1 | cut -d'=' -f2- | tr -d '[:space:]' || true)"
    if [[ -n "$CONFIGURED_PATH" ]]; then
      if [[ "$CONFIGURED_PATH" != /* ]]; then
        CONFIGURED_PATH="$BACKEND_DIR/$CONFIGURED_PATH"
      fi
      if [[ -f "$CONFIGURED_PATH" ]]; then
        MODEL_READY=1
      fi
    fi
  fi

  if [[ "$MODEL_READY" -eq 0 ]]; then
    echo "[FusionPDF] Downloading local translation model (preset=$PRESET) ..."
    "$PYTHON_BIN" scripts/setup_local_model.py --preset "$PRESET" --hf-endpoint "$HF_ENDPOINT"
  fi
fi

echo "[FusionPDF] Starting local translation backend on http://$HOST:$PORT ..."
echo "[FusionPDF] Load the repository folder in chrome://extensions/ (Developer mode -> Load unpacked)."
exec "$VENV_DIR/bin/uvicorn" app.main:app --host "$HOST" --port "$PORT"
