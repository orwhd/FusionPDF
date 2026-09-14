# Translation Architecture RFC

Status: draft; no default-path change is authorized by this document.

## 1. PP-OCRv6_medium_rec Before Image-to-LLM

### Problem

The current translation path sends each paragraph crop to a multimodal LLM. We
need to compare it with a text-first path:

```text
image crop -> PP-OCRv6_medium_rec -> text -> LLM
```

The exact official model ID is `PP-OCRv6_medium_rec`. It is a text recognition
model, not a complete OCR pipeline.

### Recognition-only is not sufficient

A local probe with the cached `PP-OCRv5_server_rec` recognition model on a
two-line paragraph crop returned:

```json
{"rec_text": "", "rec_score": 0.0}
```

The same crop passed through `PP-OCRv5_server_det` produced two line polygons,
which confirms that the paragraph contains text but recognition expects a
text-line input rather than a multi-line paragraph crop. Therefore the
preferred experiment is:

```text
layout paragraph crop
  -> line detection inside the crop
  -> per-line text recognition with PP-OCRv6_medium_rec
  -> normalized text
  -> text LLM
```

Recognition-only remains one benchmark arm, but it cannot be the default until
it proves that multi-line paragraphs are handled correctly.

The local proxy benchmark with `PP-OCRv5_server_rec` and
`PP-OCRv5_server_det` produced two-line/four-line reconstruction with mean
recognition scores above 0.97, while recognition-only returned `"L"` or empty
text. `PP-OCRv6_medium_rec` itself is recognized by PaddleOCR 3.4.0 but its
model files are not available in the current restricted environment, so its
target metrics are explicitly pending rather than inferred from the proxy.

### Benchmark arms

1. `image_llm`: current paragraph image -> multimodal LLM.
2. `ocr_crop_llm`: paragraph crop -> recognition only -> text LLM.
3. `ocr_detect_rec_llm`: paragraph crop -> line detection -> per-line
   recognition -> text LLM.

All arms use the same PDFs, pages, layout blocks, target language, Provider,
model, timeout, batching, and cache state.

### Metrics

The benchmark must record, per block and per PDF:

- OCR text and per-line confidence; empty output and invalid UTF-8 are failures.
- OCR character/word error rate against manual reference text.
- prompt tokens, completion tokens, total tokens, and cost by the Provider's
  published rates.
- OCR latency, Provider latency, end-to-end p50/p95 latency, CPU peak RSS.
- quality by scenario: Chinese, English, mixed-language, formulas, tables,
  rotated text, low-resolution scans, multi-column text, and list structure.
- fallback rate and fallback reason.

Token comparison must count the image path's image tokens as reported by the
Provider, not estimate image tokens from PNG bytes.

### Fallback policy

Fallback to the existing `image_url` path when any of these conditions is true:

- recognition output is empty or whitespace-only;
- mean or minimum line score is below the configured threshold;
- recognized character count is implausibly low for the crop area;
- line detection returns no line or collapses multiple visually distinct lines;
- formula-heavy, table-heavy, or rotated blocks always fall back to
  `image_url` unless that exact scenario has passed the benchmark gate;
- the Provider rejects the text payload or returns invalid output.

Fallback is per block. A failed OCR block must not disable the text-first path
for unrelated blocks.

### Privacy and packaging

Local OCR does not remove privacy risk: OCR text is still derived from the
user's document and is sent to the external Provider. Privacy disclosures must
state that either image content or extracted text may be transmitted.

The extension must not download OCR code or model files remotely. If OCR is
ever packaged with the extension, all assets must be local MV3 resources. For
the current architecture, the preferred location is the local backend process.

### Decision gate

Do not switch the default path until:

- the line-detection plus recognition arm is measured on the full benchmark;
- token and cost savings exceed the configured target;
- OCR error rate is below the quality threshold;
- low-confidence fallback passes end-to-end tests;
- privacy documentation is updated.

## 2. Document-Level Context

### Correct terminology

The feature is a session-level summary/outline context. It is not model
fine-tuning, learning, or permanent document storage. The Provider sees only
the material selected for a request and the backend retains it only for the
document session.

### Proposed pipeline

```text
sent text from OCR or image fallback
  -> page-level summaries
  -> hierarchical document outline
  -> bounded context sent with each translation request
```

Only the minimum needed context should be sent. The complete PDF must not be
sent by default.

### Cost and lifecycle

- Default state: disabled.
- Estimate and cap prompt tokens, completion tokens, total cost, and maximum
  pages per document before enabling the feature.
- Context is cached in memory and expires with `SESSION_TTL_SECONDS`.
- Re-layout invalidates page summaries and dependent document context.
- No API Key, Authorization header, or full document body may be logged.
- Each translation result should eventually record the path used
  (`image_llm`, `ocr_detect_rec_llm`, fallback, context version) internally.
- Exposing that metadata to the frontend requires a separate OpenAPI change.

### Privacy gate

Privacy disclosure must cover extracted text, page summaries, document outline,
Provider retention behavior, and the fact that context generation may send
more document content than a single-block translation.

## 3. Streaming Translation Protocol

### Contract rule

The current JSON response cannot silently become a stream. A versioned endpoint
and OpenAPI update are required before implementation.

Recommended experiment:

```text
POST /api/v2/documents/{document_id}/translations/stream
Accept: text/event-stream
Content-Type: text/event-stream
```

This route is implemented in `app/api_stream.py` and its contract remains in
`contracts/experimental/streaming-openapi.yaml`. Event-stream tests cover
start/delta/done/error, complete-only caching, error isolation, and client
cancellation in `tests/test_streaming.py`. It is still not part of the stable
`contracts/openapi.yaml`.

SSE is preferred over NDJSON because browser clients and Proxy layers commonly
support it, and it has a clear event boundary plus heartbeat mechanism.

### Events

```text
event: start
data: {"block_id":"...","target_language":"..."}

event: delta
data: {"block_id":"...","text":"partial text"}

event: done
data: {"block_id":"...","text":"complete text","cached":false}

event: error
data: {"code":"provider_timeout","message":"...","block_id":"..."}
```

Events must not contain API Keys, Authorization headers, raw Provider request
bodies, or complete user documents.

### Upstream behavior

- Call the Provider with `stream=true`.
- Parse upstream SSE/NDJSON incrementally and forward only normalized deltas.
- Cancel the upstream request when the client disconnects.
- Write to the final cache only after a complete successful response.
- Never cache partial, cancelled, or errored output.
- Preserve newlines and bullet structure in the final text exactly like the
  current non-streaming path.

### Acceptance

- Frontend can display incremental text per block.
- Final streamed text equals the cached non-streaming text.
- Client cancellation stops upstream work and does not create repeated billing.
- Error and reconnect behavior is deterministic.
- Existing JSON endpoints remain unchanged during the experiment.
