# Translation Path Benchmark Runbook

This runbook is for experiments only. It does not change the default
image-to-multimodal-LLM translation path.

The proposed SSE contract is isolated in
`contracts/experimental/streaming-openapi.yaml`; the stable OpenAPI file does
not declare an unimplemented route.

## Harness

The harness is:

```text
backend/scripts/translation_path_benchmark.py
```

It compares:

- `image_llm`
- `ocr_crop_llm`
- `ocr_detect_rec_llm`

It records OCR text and confidence, fallback decisions, Provider usage and
cost fields when available, and end-to-end latency.

## Target command

Run from `backend/` after making `PP-OCRv6_medium_rec` available locally:

```bash
python3 scripts/translation_path_benchmark.py \
  --pdf /absolute/path/paper.pdf \
  --pages 1,2 \
  --rec-model PP-OCRv6_medium_rec \
  --det-model PP-OCRv5_server_det \
  --mode image_llm ocr_crop_llm ocr_detect_rec_llm \
  --provider-base-url https://api.openai.com/v1 \
  --provider-model gpt-4o-mini \
  --input-cost-per-million 0 \
  --output-cost-per-million 0 \
  --output /private/tmp/translation-path-benchmark.json
```

Inject the Provider key only through the environment:

```bash
export FUSIONPDF_PROVIDER_API_KEY="$(your-secret-manager-command)"
```

To use a different environment variable name without exposing its value:

```bash
--provider-api-key-env MY_PROVIDER_SECRET_ENV
```

Do not pass the key on the command line, put it in command history, output JSON,
source control, CI arguments, exception messages, or logs. The harness redacts
the resolved key from captured error strings.

## Reference scoring

Optional `--reference-json` format:

```json
{
  "1": ["ground-truth paragraph 1", "ground-truth paragraph 2"],
  "2": ["ground-truth paragraph 1"]
}
```

The harness calculates character error rate and word error rate per block when
reference text is supplied.

## Current local proxy result

`PP-OCRv6_medium_rec` is recognized by PaddleOCR 3.4.0, but the model source is
not available in the current restricted environment. A proxy run with cached
`PP-OCRv5_server_rec` and `PP-OCRv5_server_det` on the two-paragraph regression
PDF produced:

| Path | Paragraph 1 | Paragraph 2 |
| --- | --- | --- |
| recognition only | `"L"`, score 0.519, fallback required | empty, score 0.0, fallback required |
| detection + recognition | full four-line text, mean score 0.987 | full two-line text, mean score 0.974 |

This is strong evidence that `PP-OCRv6_medium_rec` must be evaluated with line
detection first. Recognition-only is not a safe replacement for the current
paragraph image path.

`PP-OCRv6_medium_rec` target measurements remain pending until its local model
files and an external Provider credential are available.

## Required benchmark matrix

| Scenario | Minimum samples | Required comparison |
| --- | ---: | --- |
| Chinese body text | 10 pages | CER, token cost, latency |
| English body text | 10 pages | CER/WER, token cost, latency |
| Mixed-language text | 5 pages | language preservation |
| Formula-heavy text | 5 pages | symbol and inline formula errors |
| Tables | 5 pages | layout collapse and fallback rate |
| Rotated text | 5 pages | detection and recognition confidence |
| Low-resolution scans | 5 pages | fallback rate and translation quality |

Use the same Provider, model, prompt, page set, cache state, and CPU thread
settings for all arms. Record the raw OCR text and Provider response for each
block so the results can be audited without storing credentials.
