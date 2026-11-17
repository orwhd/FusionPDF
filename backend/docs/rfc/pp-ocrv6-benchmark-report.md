# PP-OCRv6_medium_rec OCR Benchmark Report

Status: OCR-only benchmark completed; Provider comparison pending credentials.

## Environment

- Model ID: `PP-OCRv6_medium_rec`
- Model source: official Paddle BOS inference archive
- Local path: `/Users/zhich/.paddlex/official_models/PP-OCRv6_medium_rec`
- Benchmark runtime: isolated PaddleOCR 3.7.0 / PaddleX 3.7.2 environment
- Detection model: `PP-OCRv5_server_det`
- Provider: not configured; `FUSIONPDF_PROVIDER_API_KEY` was not set

The model loaded successfully only after using PaddleOCR/PaddleX 3.7. The
globally installed PaddleOCR 3.4.0/PaddleX 3.4.2 does not register this model.

## Model Resource Measurements

| Metric | Result |
| --- | ---: |
| Model load time | 1.449 s |
| Peak RSS after load | 1053.5 MB |
| Peak RSS after inference | 1071.1 MB |
| Paragraph crop inference | 0.101 s |

## Dataset

Seven real or real-document-derived page cases were used:

| Case | Categories |
| --- | --- |
| NCF page 1 | English, formula |
| NCF page 3 | English, formula, table |
| SASRec page 1 | English, multi-column |
| Creative Learning Design Chinese page 2 | Chinese, mixed, list |
| Sodium/potassium paper page 1 | English, rotated side text |
| MCM report page 2 | English, list/bullets |
| NCF page 1 low-resolution variant | English, low-resolution |

## Aggregate OCR Results

| Path | Blocks | Empty | Low confidence | Fallback | Mean score | OCR p50 | OCR p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| recognition only | 99 | 47 | 70 | 70 | 0.7529 | 0.0446 s | 0.1279 s |
| detection + recognition | 99 | 0 | 8 | 8 | 0.9535 | 0.4117 s | 3.1173 s |

Detection plus recognition clearly outperformed recognition-only. The
recognition-only path failed primarily by returning empty text or low-confidence
fragments.

## Scenario Results

| Scenario | Recognition-only CER | Detection + recognition CER | Detection + recognition fallback |
| --- | ---: | ---: | ---: |
| English + formula | 0.9350 | 0.0037 | 0/13 |
| English + formula + table | 0.5111 | 0.0308 | 0/14 |
| English multi-column | 0.7215 | 0.0074 | 0/10 |
| Chinese + mixed + list | 0.1241 | 0.0950 | 0/25 |
| English rotated side text | 0.7410 | 0.0030 | 0/13 |
| English bullets | 0.3754 | 0.0661 | 0/11 |
| Low-resolution English | no text reference | no text reference | 8/13 |

For digital PDFs, the text layer was used as the CER/WER reference. The
low-resolution image variant has no reference text, so its CER/WER remains
`null` rather than inferred.

## Provider Comparison

The required Provider comparison could not run because
`FUSIONPDF_PROVIDER_API_KEY` was not present in the user environment. No token,
cost, Provider latency, or end-to-end latency claims are made for
`image_llm` versus text-first LLM.

The harness is ready for that run and reads the key only from the environment.

## Recommendation

Keep the default `/api/v1` path as `image_url -> multimodal LLM`.

The OCR-first path remains experimental because:

- text-first requires detection plus per-line recognition, not recognition-only;
- the detection plus recognition p95 OCR latency reached 3.1173 s;
- low-resolution input triggered fallback on 8/13 blocks;
- formula, table, and rotated documents must continue to force `image_url`
  fallback until their Provider quality is measured;
- Provider token/cost savings have not been measured without an API key.

Raw benchmark output:

```text
/private/tmp/ocrv6-formal-benchmark/summary.json
```

