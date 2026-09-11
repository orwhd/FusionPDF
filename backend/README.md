# FusionPDF Backend

FastAPI backend for the FusionPDF Chrome extension. It implements only the
required flow: PDF upload, paragraph text-block location with PaddleOCR
`PP-DocLayout_plus-L`, and image-based translation through an OpenAI-compatible
chat completion API.

The backend deliberately excludes formula recognition, table extraction, chart
understanding, document analysis, local translation models, user accounts, and
database persistence.

## Run

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

OpenAPI is available at `http://127.0.0.1:8000/docs`. The shared contract is in
`../contracts/openapi.yaml`.

## Test

```bash
cd backend
pytest
```

The tests use fake layout and translation services, so they do not download or
execute the Paddle model.
