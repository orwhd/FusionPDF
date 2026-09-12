# FusionPDF

This repository contains the Figma-matched UI/UX implementation for the
FusionPDF Chrome extension. It uses Manifest V3, renders local PDFs with
PDF.js, and integrates with the shared OpenAPI contract.

Backend implementation lives in `backend/`. The shared API contract lives in
`contracts/openapi.yaml`. The frontend remains at the repository root so that
the extension can still be loaded unpacked without changing its paths.

## Run locally

```bash
npm install
npm run dev
```

Open `http://localhost:4173/reader.html` to inspect the UI in a standard browser.

In the reader, use trackpad pinch or `Ctrl`/`Cmd` + mouse wheel to zoom the PDF. `Ctrl`/`Cmd` + `+`, `-`, and `0` also zoom in, zoom out, and reset to `100%`.

The frontend calls `http://127.0.0.1:8000/api/v1` by default. Start the backend separately:

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Tests

```bash
npm test
cd backend && python3 -m pytest
```

## Load as a Chrome extension

1. Open `chrome://extensions`.
2. Enable Developer mode.
3. Choose **Load unpacked**.
4. Select this repository directory.
5. Pin FusionPDF and click the extension action. The reader opens in a full tab.

The extension action opens a full tab because the designed `1440 x 924` reader does not fit inside a Chrome popup or side panel. The manifest requests host access only for the local backend at `http://127.0.0.1:8000/*`.

## Collaboration

See `docs/git-workflow.md` for branch, worktree, and integration conventions.
