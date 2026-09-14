# RFC: Streaming Translation UI Readiness

Status: blocked on backend OpenAPI and SSE implementation.

The frontend must not call an experimental streaming endpoint or infer an
event format before the backend route is implemented and frozen in OpenAPI.
No `/api/v2` integration is allowed in advance.

## Required Backend Contract

Before frontend implementation, OpenAPI must define:

- A versioned streaming route.
- Authentication/configuration behavior equivalent to the current JSON route.
- Event transport (`text/event-stream` or another explicitly frozen format).
- Event ordering and whether deltas are incremental or cumulative.
- Start, delta, completion, cancellation, and error events.
- Whether partial output is retained on timeout or provider failure.

## Frontend Readiness

Once the protocol is frozen, the existing reader can:

- Consume the response with `fetch` and `ReadableStream`.
- Decode chunks and update the translation bubble incrementally.
- Propagate cancellation through the existing `AbortController`.
- Preserve already received text when an error follows partial output.
- Write the final translation cache only after the completion event.
- Avoid `innerHTML`; all provider text continues to be assigned with
  `textContent`.

The existing `http://127.0.0.1:8000/*` host permission is sufficient. No new
Chrome permission is required.
