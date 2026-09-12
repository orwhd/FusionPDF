# PicoDet Two-Paragraph Regression

## Decision

`PicoDet-S_layout_17cls` is rejected as the default layout model for this
backend. It cannot recover the complete second paragraph on the exact
two-paragraph PDF used by the independent test, even after scanning
`threshold`, `layout_nms`, `layout_unclip_ratio`, and
`layout_merge_bboxes_mode`.

The stable default is restored to:

```bash
LAYOUT_MODEL_NAME=PP-DocLayout_plus-L
LAYOUT_CONFIDENCE_THRESHOLD=0.6
```

## Reproduction

The regression PDF is one page with two body paragraphs. Run from `backend/`:

```bash
python3 scripts/picodet_layout_regression.py --output /private/tmp/picodet-layout-regression.json
```

The script embeds the exact 1.4 KB PDF as base64, runs both models directly,
and writes every box from the 240 parameter combinations. To use another PDF:

```bash
python3 scripts/picodet_layout_regression.py --pdf /absolute/path/paper.pdf --output /private/tmp/picodet-layout-regression.json
```

## Coordinate Verification

The backend's subset PDF, coordinate scaling, and prediction parsing path were
verified independently. Direct model output and `PaddleLayoutService` output
are identical after the documented 2-point padding is applied.

| Model/config | Service bbox after padding | Confidence |
| --- | --- | ---: |
| PP-DocLayout_plus-L @ 0.6, paragraph 1 | `[66.4912, 140.3198, 534.7429, 214.3841]` | 0.957373 |
| PP-DocLayout_plus-L @ 0.6, paragraph 2 | `[66.6365, 300.4768, 508.7678, 336.8771]` | 0.938996 |
| PicoDet @ 0.4 | `[70.5967, 142.6919, 532.9295, 215.4421]` | 0.886511 |
| PicoDet @ 0.4, second paragraph | not returned | - |
| PicoDet @ 0.3, second paragraph | `[111.0648, 302.0318, 398.7187, 336.5521]` | 0.302075 |

The PicoDet @ 0.3 candidate has IoU `0.617`, recall `0.617`, precision-like
coverage `1.000`, and area ratio `0.617` relative to the complete paragraph.
It covers only the center of the line and cannot be used as a complete block.

## Parameter Matrix

The matrix contains 240 successful runs:

- `threshold`: `0.0, 0.2, 0.3, 0.4, 0.5, 0.6`
- `layout_nms`: `true, false`
- `layout_unclip_ratio`: `null, 0.1, 0.5, 1.0, 2.0`
- `layout_merge_bboxes_mode`: `null, union, large, small`

No legal `text` box reached an acceptable paragraph IoU. The maximum IoU for
the second paragraph was `0.617`. `layout_nms` did not recover the missing
paragraph, and `layout_merge_bboxes_mode=large` removed the available text
candidate.

`layout_unclip_ratio=1.8` and `2.0` can numerically reach full recall by
expanding the low-confidence center fragment, but the resulting boxes extend
to the page edge:

| PicoDet unclip | Padded bbox | Recall | Precision-like | IoU |
| ---: | --- | ---: | ---: | ---: |
| none | `[111.0648, 302.0318, 398.7187, 336.5521]` | 0.617 | 1.000 | 0.617 |
| 1.6 | `[25.9690, 292.8760, 483.8150, 345.7080]` | 0.944 | 0.628 | 0.605 |
| 1.8 | `[0.0000, 289.8240, 512.1800, 348.7600]` | 1.000 | 0.533 | 0.533 |
| 2.0 | `[0.0000, 286.7717, 540.5457, 351.8122]` | 1.000 | 0.458 | 0.458 |

This is not a valid fix because the paragraph boundary is materially worse
than the old model.

## Recommendation

- Keep `PP-DocLayout_plus-L` as the default.
- Keep PicoDet available only via explicit environment configuration for
  experiments.
- Do not merge a PicoDet default change until a model upgrade or a separately
  validated paragraph-recovery algorithm passes this regression and broader
  real-paper recall/bbox thresholds.
