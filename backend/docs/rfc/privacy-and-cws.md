# Privacy and Chrome Web Store Compliance

This document covers the planned OCR-first, document-context, and streaming
features. It does not enable any of those features.

## User document data

The following remain user document data even when processed locally:

- paragraph crops and images;
- OCR output text;
- page summaries and document outlines;
- translation context derived from a document;
- translation results.

If any of these values are sent to an external translation Provider, the
extension privacy disclosure must say so clearly.

## Provider disclosure

The privacy policy must disclose:

- whether image crops or extracted text are transmitted;
- that the selected Provider and model may retain or process data according to
  its own policy;
- which user action triggers transmission;
- that document context may send additional selected text, while the full PDF
  is not sent by default;
- how session data is deleted and when it expires.

The current v1 image path and any future OCR-first path both transmit document
data to the Provider. Local OCR does not make the downstream text private.

## Credentials and logs

- Provider keys must be injected through environment variables or a protected
  secret manager, never CLI arguments.
- API keys must not appear in JSON output, logs, exceptions, traces, analytics,
  source control, or CI arguments.
- Authorization headers and raw Provider request bodies must not be logged.
- Session cache entries keep only translation text and non-secret routing
  fields. API keys are excluded from cache keys.

## Chrome extension constraints

- No remote code execution and no `eval`.
- No CDN-loaded OCR code or models.
- No remote OCR model download from the extension.
- If OCR assets are ever bundled with the extension, they must be local MV3
  resources reviewed as part of the extension package.
- The recommended OCR location remains the local backend process.
- Streaming uses the existing backend fetch path; no new Chrome permission is
  required by the proposed SSE contract.
- Every newly requested permission must map to one concrete API call and have a
  separate user-facing justification.

## Session lifecycle

- Document context is disabled by default.
- Document summaries and context use in-memory session storage.
- They expire with `SESSION_TTL_SECONDS`.
- Re-layout invalidates page summaries and dependent context.
- Session deletion removes derived context and translation cache entries.
- Full PDFs are not persisted by the context feature.

## Release gate

The OCR-first path, document context, and streaming path cannot be enabled
until the benchmark, cost caps, fallback behavior, OpenAPI contract, privacy
policy, and Chrome Web Store listing are updated and reviewed together.

