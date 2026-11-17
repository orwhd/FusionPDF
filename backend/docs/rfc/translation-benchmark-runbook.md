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

## Formal v6 result

The formal OCR-only run used the official `PP-OCRv6_medium_rec` model in an
isolated PaddleOCR 3.7.0 / PaddleX 3.7.2 environment. Recognition-only produced
47 empty blocks out of 99; detection plus per-line recognition produced zero
empty blocks and a mean recognition score of 0.9535.

The full measurements, scenario breakdown, resource usage, and provider
limitations are in `pp-ocrv6-benchmark-report.md`. The Provider comparison
remains pending because `FUSIONPDF_PROVIDER_API_KEY` was not injected.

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
