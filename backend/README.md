# FusionPDF Backend (Local-First Translation)

FastAPI backend for the FusionPDF Chrome extension. It runs **100% locally** without calling external cloud translation APIs:

1. **Layout Detection**: Locates translatable body paragraphs, abstracts, and figure captions with PaddleOCR `PP-DocLayout_plus-L`.
2. **Native Text Extraction (`BlockExtractor`)**: Extracts and normalizes native PDF text via PyMuPDF (`<2 ms`, de-hyphenating wrapped academic columns, preserving list breaks, and detecting missing/garbled text layers for Phase 2 OCR/vision fallback).
3. **Priority Dual-Queue Scheduler (`PriorityTranslationScheduler`)**:
   - **P0 Hover Preemption**: Immediate priority for hovered blocks; aborts active token generation instantly if the user moves the pointer away (`AbortController` disconnect).
   - **P1 Background Page Prefetch**: Silently pre-translates remaining blocks on visible pages into the active session target language so subsequent hovers hit memory cache in `0 ms`.
4. **Managed Local `llama.cpp` Engine (`LlamaCppEngine`)**: Supervises a local `llama-server` child process with Apple Metal / GPU acceleration, supporting **Google TranslateGemma-4B** (55 languages, default) and **Tencent Hy-MT2-1.8B** (38 languages).

## Quick Start (macOS / Apple Silicon)

```bash
# 1. Install llama.cpp (provides Metal-accelerated llama-server)
brew install llama.cpp

# 2. Set up Python environment & download default GGUF model (TranslateGemma-4B Q4_K_M)
cd backend
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dev]'
python3 scripts/setup_local_model.py --preset translategemma
# (Optional lighter 1.1 GB model: python3 scripts/setup_local_model.py --preset hy-mt)

# 3. Start local backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

OpenAPI docs are available at `http://127.0.0.1:8000/docs`. Note that in local-first mode, `/api/v1/health` reports `translation_configured: true` automatically once `llama-server` and the local `.gguf` file are present—no API key or URL is needed in the frontend sidebar.

## Tests

```bash
cd backend
pytest
```
