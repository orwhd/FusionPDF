# PicoDet Layout Benchmark

> Final decision: `PicoDet-S_layout_17cls` is not approved as the default
> layout model. It misses the second paragraph on the exact two-paragraph
> regression PDF. See `picodet-layout-regression.md` for the blocking evidence.

## Scope

The backend was evaluated with `PicoDet-S_layout_17cls` as a replacement for
`PP-DocLayout_plus-L`. The public API, response schema, error codes, document
storage layout, and translation flow were not changed.

- Environment: PaddleOCR 3.4.0, PaddleX 3.4.2, CPU, Python 3.9
- Comparison set: 8 local Chinese/English papers and reports, first 2 pages each
- Matching rule: text boxes matched at IoU >= 0.5 against the old model's output
- The old model is a proxy reference, not manually annotated ground truth
- Precision evaluation is limited to `label=text` blocks that can enter the
  translation flow. Non-translation categories are only relevant when a body
  paragraph is misclassified and therefore missed.

## Model Size and Cold Start

| Metric | PP-DocLayout_plus-L | PicoDet-S_layout_17cls |
| --- | ---: | ---: |
| Weight file | 123 MB | 4.6 MB |
| Local cache on disk | 124 MB | 5.4 MB |
| Cold model load | 0.999 s | 1.243 s |
| Peak RSS after load | 1147.8 MB | 1082.8 MB |
| Peak RSS after inference | 1210.6 MB | 1161.4 MB |
| 10-page inference | 6.711 s | 0.965 s |

Paddle's local runtime accounts for roughly 430 MB before either model is
created, so runtime peak memory falls much less than model size. The measured
inference speedup is approximately 6.9x.

## Per-page Latency

Each latency measurement uses a two-page subset PDF, matching the backend's
existing temporary-PDF call path.

| Model and threshold | Mean | Minimum | Maximum |
| --- | ---: | ---: | ---: |
| PP-DocLayout_plus-L @ 0.6 | 0.872 s | 0.689 s | 0.950 s |
| PicoDet-S_layout_17cls @ 0.4 | 0.130 s | 0.107 s | 0.161 s |
| PicoDet-S_layout_17cls @ 0.5 | 0.135 s | 0.114 s | 0.177 s |
| PicoDet-S_layout_17cls @ 0.6 | 0.168 s | 0.111 s | 0.258 s |

## Threshold Comparison

| New threshold | New text blocks | Matched | Old-only proxy misses | New-only proxy additions |
| ---: | ---: | ---: | ---: | ---: |
| 0.4 | 181 | 124 | 42 | 57 |
| 0.5 | 150 | 115 | 51 | 35 |
| 0.6 | 119 | 96 | 70 | 23 |

The old model produced 166 text blocks. These aggregate counts are useful for
performance comparison, but they do not establish paragraph-level recall. The
two-paragraph regression later exposed a blocking miss that is hidden by these
aggregate counts. PicoDet is therefore rejected as the default model.

For matched boxes at threshold 0.4:

- Mean IoU: 0.864
- Median IoU: 0.901
- Mean new/old area ratio: 1.011
- Mean normalized center offset: 0.0048

## Scenario Results at Threshold 0.4

| Scenario | Old text | New text | Matched | Old-only | New-only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-column pages | 110 | 124 | 86 | 24 | 38 |
| Text boxes <= 14.5 pt high | 52 | 48 | 25 | 27 | 23 |

Observed quality risks:

- PicoDet often returns more line-level fragments than the old model. This
  changes block granularity but not the API shape or `label=text` filtering.
- List-heavy/outline pages can lose short bullet fragments. Raising recall with
  threshold 0.4 reduces this issue, but it does not eliminate it.
- Small-text recall is lower than the old model when exact IoU matching is
  required, although visual overlays show that many differences are due to
  box fragmentation instead of complete misses.

Example coordinate evidence:

- List-heavy MCM report page 2: the old model found text at
  `[105.1, 157.3, 533.8, 181.9]`, `[141.8, 392.6, 527.7, 403.6]`, and
  `[105.7, 437.1, 528.2, 487.5]`; PicoDet at 0.4 did not return an IoU match.
- The survey contents page is a weak case for both models because its title
  page contains sparse headings and a rotated identifier rather than body
  paragraphs.

## Configuration

Set both variables to return to the previous behavior without changing code:

```bash
LAYOUT_MODEL_NAME=PicoDet-S_layout_17cls
LAYOUT_CONFIDENCE_THRESHOLD=0.4
```

This selection is experimental only. The stable default remains
`PP-DocLayout_plus-L` at `0.6`.
