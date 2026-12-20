# FusionPDF Backend (Local-First Translation)

FastAPI backend for the FusionPDF Chrome extension. Runs **100% locally** via a managed `llama.cpp` (`llama-server`) subprocess — no cloud API keys or external translation services required.

## Architecture

1. **Web & Contextual Translation (`/api/v2/web/translations`, `/api/v2/documents/{id}/translations`)**:
   - Supports 3 hover granularities: `word` (with `【word】` enclosing-sentence disambiguation + leak guard), `sentence` (topic-anchored single-sentence translation + context-leakage guard), and `paragraph`.
   - Frozen `/api/v1` PDF endpoints remain backward-compatible with `contracts/openapi.yaml`.
2. **Priority Dual-Queue Scheduler (`PriorityTranslationScheduler`)**:
   - **P0 Hover Preemption**: Immediate priority for hovered targets; cancels in-flight generation automatically when the client disconnects.
   - **P1 Background Page Prefetch**: Silently pre-translates visible PDF blocks into memory cache.
3. **Managed Local `llama.cpp` Engine (`LlamaCppEngine`)**:
   - Supervises a local `llama-server` child process on `127.0.0.1:18080` with Apple Metal / GPU acceleration (`LLAMA_GPU_LAYERS=-1`).
   - Supports **Tencent Hy-MT3-1.8B** (`hy-mt`, default, ~1.26 GiB, 102 languages) and **Google TranslateGemma-4B** (`translategemma`, ~2.5 GiB, 55 languages), plus custom fine-tuned GGUF checkpoints.
4. **Optional PDF Layout & OCR (`[pdf-ocr]` extra)**:
   - Native PDF text and word boxes are extracted directly via PyMuPDF (`<2 ms`).
   - Installing `.[pdf-ocr]` adds PaddleOCR (`PP-DocLayout_plus-L` + offline OCR fallback) for local PDF paragraph layout and scanned PDFs.

## Quick Start

From the repository root, run the one-command launcher:

```bash
./scripts/start_local.sh
```

Or set up manually inside `backend/`:

```bash
# 1. Install llama.cpp (provides Metal/GPU-accelerated llama-server)
brew install llama.cpp

# 2. Create Python environment & install dependencies
cd backend
uv venv .venv --python 3.11   # or: python3 -m venv .venv
source .venv/bin/activate

# Lightweight install (for webpage & ePDF hover translation, ~35 MB):
uv pip install -e .
# OR full install including PaddleOCR for local PDF layout & OCR:
# uv pip install -e '.[pdf-ocr]'

# 3. Download default local GGUF model (Hy-MT3-1.8B Q4_K_M, ~1.26 GiB)
python3 scripts/setup_local_model.py --preset hy-mt
# Or configure your own local/fine-tuned GGUF file:
# python3 scripts/setup_local_model.py --preset hy-mt --custom-model /path/to/model.gguf

# 4. Start backend on port 18100 (matches the Chrome extension default)
uvicorn app.main:app --host 127.0.0.1 --port 18100
```

Health check: `http://127.0.0.1:18100/api/v1/health` (reports `"translation_configured": true` automatically once `llama-server` and a GGUF model are present).  
OpenAPI docs: `http://127.0.0.1:18100/docs`.

## Configuration

Copy `backend/.env.example` to `backend/.env` (or let `setup_local_model.py` generate it automatically). Key settings:

- `LOCAL_MODEL_PATH` — Path to the `.gguf` file under `backend/models/`
- `LOCAL_MT_PROFILE` — `hy-mt` (default) or `translategemma`
- `LLAMA_GPU_LAYERS` — `-1` to offload all layers to Metal/CUDA GPU, `0` for CPU-only
- `LLAMA_PARALLEL_SLOTS` — Concurrent `llama-server` inference slots (default `6`)

## Tests

```bash
cd backend
uv pip install -e '.[dev]'
pytest
```
