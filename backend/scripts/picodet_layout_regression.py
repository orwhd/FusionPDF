from __future__ import annotations

import argparse
import base64
import json
import tempfile
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fitz
from paddleocr import LayoutDetection


BASELINE_MODEL = "PP-DocLayout_plus-L"
PICODET_MODEL = "PicoDet-S_layout_17cls"
BASELINE_THRESHOLD = 0.6
BOX_PADDING = 2.0

THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6]
NMS_VALUES = [True, False]
UNCLIP_VALUES = [None, 0.1, 0.5, 1.0, 2.0]
MERGE_VALUES = [None, "union", "large", "small"]

# Exact regression fixture used by the independent test.
REGRESSION_PDF_BASE64 = (
    "JVBERi0xLjcKJcK1wrYKCjEgMCBvYmoKPDwvVHlwZS9DYXRhbG9nL1BhZ2VzIDIgMCBSPj4KZW5kb2JqCgoyIDAgb2JqCjw8L1R5cGUvUGFnZXMvQ291bnQgMS9LaWRzWzQgMCBSXT4+CmVuZG9iagoKMyAwIG9iago8PC9Gb250PDwvaGVsdiA1IDAgUj4+Pj4KZW5kb2JqCgo0IDAgb2JqCjw8L1R5cGUvUGFnZS9NZWRpYUJveFswIDAgNjEyIDc5Ml0vUm90YXRlIDAvUmVzb3VyY2VzIDMgMCBSL1BhcmVudCAyIDAgUi9Db250ZW50c1s2IDAgUiA3IDAgUiA4IDAgUl0+PgplbmRvYmoKCjUgMCBvYmoKPDwvVHlwZS9Gb250L1N1YnR5cGUvVHlwZTEvQmFzZUZvbnQvSGVsdmV0aWNhL0VuY29kaW5nL1dpbkFuc2lFbmNvZGluZz4+CmVuZG9iagoKNiAwIG9iago8PC9MZW5ndGggOTQvRmlsdGVyL0ZsYXRlRGVjb2RlPj4Kc3RyZWFtCnjaHYmxCoAwDAX3fEX+wDSmLwjiILi4CdnEscVBBxe/3yK3HHf00ByUWBqJXRkDOG7qznK9rMJReR8Nnr1vq6JkMTOo2IDihgx3RWr2X5Xcmvdu0xErLUEbfVsGFmkKZW5kc3RyZWFtCmVuZG9iagoKNyAwIG9iago8PC9MZW5ndGggMzE3L0ZpbHRlci9GbGF0ZURlY29kZT4+CnN0cmVhbQp42m1Su07AMAzc+xX5ghI7sd1IiAGJhQ2pG2KhDzHAwML3c3aKBLSq1MR27uy7ZPgc7ueBUsZHyThpmcbMkuaPdPO2vX8lKmne0/NtXZSM1VQ4W8ZOeLWKlbTppqKVs+IM9maCNU7qqrtWVBcriIrXOdBWOxJZxa6Ay1EL4ldw7GZgA2vweJYNGGCrTsg3Y+RIGRwLomrt7mV+/COF2kjSzlJAsYNILIOeEElQbSEBI1lBRXykox357mKsEAKJ1FFhQEPcnBNsECeOb14DJ4Vd5n9Ek3eLiljpBvpkJxk5j9z4QobCRdev1o5Rwj/JtVY9BC7wn0CNvDcx7ijcXQGy9tu8GMxvu0FueO7nQhIsAWrHrS2/LJNY17B17dF/ETLRWFnPIsKv47EczwlORvufVluQPczD0/ANuVmaygplbmRzdHJlYW0KZW5kb2JqCgo4IDAgb2JqCjw8L0xlbmd0aCAxNzcvRmlsdGVyL0ZsYXRlRGVjb2RlPj4Kc3RyZWFtCnjaZY69CgIxEIT7PEWe4MzmZ/YCYiHY2AnpxOrMYaGFjc/vbBBBJLDJZGe/Hfd0++bEBx7xGn3WeQqx+Pbwm1u/v7wk31Z/3maJQRMKElZ0ZKoA0QiBWqWaY/h0gcq/qya6MmZ26acuWKgrvQvK6BWdrUd3gaLatE2RI+i8o/lgvmy7RzWWWIbdpR1/wpc6San/4TWPoERzsXwh1SBEB+rxoiMzYo19oA/NndwbtzlBSAplbmRzdHJlYW0KZW5kb2JqCgp4cmVmCjAgOQowMDAwMDAwMDAwIDAwMDAxIGYgCjAwMDAwMDAwMTYgMDAwMDAgbiAKMDAwMDAwMDA2MiAwMDAwMCBuIAowMDAwMDAwMTE0IDAwMDAwIG4gCjAwMDAwMDAxNTUgMDAwMDAgbiAKMDAwMDAwMDI3NCAwMDAwMCBuIAowMDAwMDAwMzYzIDAwMDAwIG4gCjAwMDAwMDA1MjUgMDAwMDAgbiAKMDAwMDAwMDkxMSAwMDAwMCBuIAoKdHJhaWxlcgo8PC9TaXplIDkvUm9vdCAxIDAgUi9JRFs8QjVGQjI5QzQ4N0RENzgxMUUxNEY0N0NFQTJBN0Q5Mjk+PDhBN0NBNzA4Qzk2NEY4QTAyMUQ4MTkyN0JBMzQzQUExPl0+PgpzdGFydHhyZWYKMTE1NwolJUVPRgo="
)


def _payload(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        value = result.get("res", result)
        return value if isinstance(value, dict) else {}
    value = getattr(result, "json", None)
    if callable(value):
        value = value()
    if isinstance(value, dict):
        value = value.get("res", value)
        return value if isinstance(value, dict) else {}
    return {}


def _intersection(first: Sequence[float], second: Sequence[float]) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _iou(first: Sequence[float], second: Sequence[float]) -> float:
    intersection = _intersection(first, second)
    union = _area(first) + _area(second) - intersection
    return intersection / union if union else 0.0


def _union(boxes: Sequence[Sequence[float]]) -> Optional[List[float]]:
    if not boxes:
        return None
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def _write_fixture(path: Path) -> None:
    path.write_bytes(base64.b64decode(REGRESSION_PDF_BASE64))


def _run(
    model: LayoutDetection,
    pdf_path: Path,
    page_size: Tuple[float, float],
    threshold: float,
    layout_nms: bool,
    unclip: Optional[float],
    merge: Optional[str],
) -> List[Dict[str, Any]]:
    kwargs: Dict[str, Any] = {
        "batch_size": 1,
        "threshold": threshold,
        "layout_nms": layout_nms,
    }
    if unclip is not None:
        kwargs["layout_unclip_ratio"] = unclip
    if merge is not None:
        kwargs["layout_merge_bboxes_mode"] = merge

    result = _payload(list(model.predict(str(pdf_path), **kwargs))[0])
    image_shape = getattr(result.get("input_img"), "shape", None)
    if image_shape is None:
        raise RuntimeError("Paddle result did not contain input_img")
    scale_x = page_size[0] / float(image_shape[1])
    scale_y = page_size[1] / float(image_shape[0])

    boxes: List[Dict[str, Any]] = []
    for box in result.get("boxes", []):
        raw = [float(value) for value in box["coordinate"]]
        scaled = [
            raw[0] * scale_x,
            raw[1] * scale_y,
            raw[2] * scale_x,
            raw[3] * scale_y,
        ]
        padded = [
            max(0.0, scaled[0] - BOX_PADDING),
            max(0.0, scaled[1] - BOX_PADDING),
            min(page_size[0], scaled[2] + BOX_PADDING),
            min(page_size[1], scaled[3] + BOX_PADDING),
        ]
        boxes.append(
            {
                "label": box.get("label"),
                "cls_id": box.get("cls_id"),
                "score": round(float(box.get("score", 0.0)), 6),
                "raw": [round(value, 4) for value in raw],
                "scaled": [round(value, 4) for value in scaled],
                "padded": [round(value, 4) for value in padded],
            }
        )
    return boxes


def _baseline_paragraph_boxes(boxes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    text_boxes = [box for box in boxes if box["label"] == "text"]
    return sorted(text_boxes, key=lambda box: (box["scaled"][1], box["scaled"][0]))


def _evaluate(
    boxes: Sequence[Dict[str, Any]], expected: Sequence[float]
) -> Dict[str, Any]:
    text_boxes = [box for box in boxes if box["label"] == "text"]
    target_boxes = [
        box
        for box in text_boxes
        if _intersection(box["padded"], expected) > 0
    ]
    if not target_boxes:
        return {
            "target_text_count": 0,
            "best_iou": 0.0,
            "best_recall": 0.0,
            "best_precision": 0.0,
            "best_box": None,
            "text_union_iou": 0.0,
            "text_union_recall": 0.0,
            "target_boxes": [],
        }

    def metrics(box: Sequence[float]) -> Tuple[float, float, float]:
        intersection = _intersection(box, expected)
        recall = intersection / _area(expected)
        precision = intersection / _area(box) if _area(box) else 0.0
        return _iou(box, expected), recall, precision

    best = max(target_boxes, key=lambda box: metrics(box["padded"])[0])
    best_iou, best_recall, best_precision = metrics(best["padded"])
    union = _union([box["padded"] for box in target_boxes])
    union_iou = _iou(union, expected) if union is not None else 0.0
    union_recall = _intersection(union, expected) / _area(expected) if union else 0.0
    return {
        "target_text_count": len(target_boxes),
        "best_iou": round(best_iou, 4),
        "best_recall": round(best_recall, 4),
        "best_precision": round(best_precision, 4),
        "best_box": best,
        "text_union_iou": round(union_iou, 4),
        "text_union_recall": round(union_recall, 4),
        "target_boxes": target_boxes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary_directory:
        pdf_path = args.pdf or Path(temporary_directory) / "fusionpdf-e2e.pdf"
        if args.pdf is None:
            _write_fixture(pdf_path)

        with fitz.open(pdf_path) as document:
            page_size = (document[0].rect.width, document[0].rect.height)

        baseline_model = LayoutDetection(model_name=BASELINE_MODEL, device=args.device)
        picodet_model = LayoutDetection(model_name=PICODET_MODEL, device=args.device)
        baseline_boxes = _run(
            baseline_model,
            pdf_path,
            page_size,
            BASELINE_THRESHOLD,
            True,
            None,
            None,
        )
        paragraphs = _baseline_paragraph_boxes(baseline_boxes)
        if len(paragraphs) < 2:
            raise RuntimeError("Baseline must find at least two text paragraphs")
        expected = paragraphs[1]["padded"]

        records = []
        for threshold, layout_nms, unclip, merge in product(
            THRESHOLDS, NMS_VALUES, UNCLIP_VALUES, MERGE_VALUES
        ):
            boxes = _run(
                picodet_model,
                pdf_path,
                page_size,
                threshold,
                layout_nms,
                unclip,
                merge,
            )
            evaluation = _evaluate(boxes, expected)
            records.append(
                {
                    "threshold": threshold,
                    "layout_nms": layout_nms,
                    "layout_unclip_ratio": unclip,
                    "layout_merge_bboxes_mode": merge,
                    **evaluation,
                }
            )

        best_iou = max(records, key=lambda record: record["best_iou"])
        best_recall = max(records, key=lambda record: record["best_recall"])
        acceptable = [
            record
            for record in records
            if record["best_recall"] >= 0.98
            and record["best_precision"] >= 0.80
            and record["best_iou"] >= 0.80
        ]
        report = {
            "evaluation_scope": "translation text blocks only (label=text)",
            "baseline_model": BASELINE_MODEL,
            "baseline_threshold": BASELINE_THRESHOLD,
            "baseline_paragraphs": paragraphs,
            "picodet_model": PICODET_MODEL,
            "parameter_count": len(records),
            "acceptable_config_count": len(acceptable),
            "best_iou": best_iou,
            "best_recall": best_recall,
            "records": records,
        }

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(json.dumps(
            {
                "baseline_paragraph_bboxes": [box["padded"] for box in paragraphs],
                "picodet_parameter_count": len(records),
                "picodet_acceptable_configs": len(acceptable),
                "picodet_best_iou": best_iou["best_iou"],
                "picodet_best_iou_config": {
                    key: best_iou[key]
                    for key in (
                        "threshold",
                        "layout_nms",
                        "layout_unclip_ratio",
                        "layout_merge_bboxes_mode",
                        "best_box",
                    )
                },
                "recommendation": (
                    "keep_pp_doclayout_default" if not acceptable else "review_picodet"
                ),
            },
            indent=2,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
