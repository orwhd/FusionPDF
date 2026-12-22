# FusionPDF

Local-first hover translation for **any webpage**, **web ePDF viewers** (PDF.js / ReadCube / ACM ePDF), and **local PDFs** — powered by a local `llama.cpp` GGUF translation model with **zero cloud API keys required**.

## Key Features

- **3-Tier Hover Hotzones (Zero DOM Mutation)**
  - **Word (`word`)**: Hover directly on a word to translate its contextual meaning immediately.
  - **Sentence (`sentence`)**: Hover in the outer-bottom strip directly beneath a word (`0.5s`) to highlight and translate the enclosing sentence or semicolon-separated clause (handles multi-line sentences and abbreviations like `Fig.`, `e.g.`, `et al.`).
  - **Paragraph (`paragraph`)**: Hover on the paragraph outer margin or trailing blank space (`0.5s`) to translate the full paragraph.
  - Clean inter-word gaps with sticky cursor tracking once a translation is active.
- **100% Local Translation & Lightweight Image OCR**: Runs `Hy-MT3-1.8B` (default, 102 languages, ~1.26 GiB) or `TranslateGemma-4B` (55 languages) locally via `llama-server`, plus lightweight `RapidOCR` (ONNX) to hover-translate text inside webpage `<img>` / `<canvas>` elements (auto-hover on large images or right-click **识别图片文字 (OCR)**).
- **Right-Click & Popup Controls**: Toggle website hover translation or the 50%-opacity blue debug hotzones directly from the Chrome right-click context menu or extension popup.
- **Dedicated Local PDF Reader**: Open local PDFs in a full tab from the popup or context menu with PDF.js rendering and optional PaddleOCR layout/OCR support.

---

## Quick Start (~2 Minutes)

### 1. Install `llama.cpp` (provides `llama-server`)

- **macOS (Apple Silicon / Intel)**:
  ```bash
  brew install llama.cpp
  ```
- **Linux / Windows**: Install prebuilt binaries from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and ensure `llama-server` is on your `PATH`.

### 2. Start the Local Translation Backend (`127.0.0.1:18100`)

```bash
./scripts/start_local.sh
```

What `./scripts/start_local.sh` does automatically:
1. Creates `backend/.venv` and installs lightweight backend dependencies (~35 MB, no PaddleOCR required for webpage hover translation).
2. Downloads the default `Hy-MT3-1.8B-Q4_K_M.gguf` model (~1.26 GiB) into `backend/models/` if no model is configured yet.
3. Starts the FastAPI backend on `http://127.0.0.1:18100` (matching the Chrome extension default).

Useful options:
- Mainland China Hugging Face mirror:
  ```bash
  ./scripts/start_local.sh --hf-endpoint https://hf-mirror.com
  ```
- Also enable PaddleOCR for local PDF layout detection & scanned PDFs:
  ```bash
  ./scripts/start_local.sh --with-pdf-ocr
  ```
- Use your own local or fine-tuned GGUF model (e.g., an AutoKGS fine-tuned HY-MT3 GGUF):
  ```bash
  ./scripts/start_local.sh --preset hy-mt --custom-model /path/to/your-model.gguf
  ```

### 3. Load the Chrome Extension

1. Open `chrome://extensions/` in Chrome (or Chromium / Arc / Edge).
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select this repository root directory.
4. Open any webpage and hover directly on a word (instant), or pause `0.5s` on the strip below a word (sentence) or a paragraph edge (full paragraph)!
   - Right-click any page to toggle **显示 50% 蓝色热区** or **网页悬浮翻译**.
   - Click the toolbar icon to switch target language, font size, or open the local PDF reader.

---

## Manual Backend Setup (Windows / Custom Environments)

See [backend/README.md](backend/README.md) for manual `venv` / `uv` setup steps and environment variables (`backend/.env.example`).

## Development & Tests

```bash
# Frontend & Chrome extension tests
npm test

# Backend tests (install dev extras first: pip install -e '.[dev]')
cd backend && .venv/bin/pytest
```

## Project Layout

- `manifest.json`, `background.js`, `popup.*`, `content/web-translator.js` — Chrome MV3 extension & zero-mutation Shadow DOM website overlay
- `reader.html`, `app.js`, `api.js`, `styles.css` — Dedicated local PDF reader UI
- `backend/` — Local-first FastAPI server, `llama-server` process manager, context builder, and PaddleOCR layout/OCR pipeline
- `contracts/openapi.yaml` — Frozen `/api/v1` API contract
- `scripts/start_local.sh` — One-command local backend bootstrap & launcher
