from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import fitz

from app.services.extractor import ExtractedWordBox, synthesize_word_boxes_for_line


logger = logging.getLogger(__name__)

_BULLET_LINE_RE = re.compile(r"^(?:[•●○▪▫‣·*\-–—]|\(?\d{1,3}[.)]|[A-Za-z][.)])\s+")
_HYPHEN_WRAP_RE = re.compile(r"[A-Za-z\u00C0-\u024F]-$")
_LOWER_START_RE = re.compile(r"^[a-z\u00DF-\u024F]")


def _is_cjk(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return 0x3000 <= cp <= 0x9FFF or 0xFF00 <= cp <= 0xFFEF


def reflow_ocr_lines(raw_text: str) -> str:
    """Reflow wrapped visual OCR lines into clean paragraphs while preserving list bullets."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    parts: List[str] = [lines[0]]
    for curr in lines[1:]:
        if _BULLET_LINE_RE.match(curr):
            parts.append("\n" + curr)
            continue
        prev = parts[-1]
        if _HYPHEN_WRAP_RE.search(prev) and _LOWER_START_RE.match(curr):
            parts[-1] = prev[:-1] + curr
        elif _is_cjk(prev[-1]) and _is_cjk(curr[0]):
            parts[-1] = prev + curr
        else:
            parts.append(" " + curr)
    return "".join(parts).strip()


class HybridOcrFallbackExtractor:
    """In-process offline PaddleOCR fallback for vector-outlined, custom-CMap, or scanned PDFs."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._paddle_ocr: Any = None
        self._paddle_lock = threading.Lock()

    def warmup(self) -> None:
        with self._paddle_lock:
            self._ensure_model_locked()

    def _ensure_model_locked(self) -> Any:
        if self._paddle_ocr is not None:
            return self._paddle_ocr
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            from paddleocr import PaddleOCR

            self._paddle_ocr = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device=self.device,
            )
        except Exception as exc:
            logger.warning("PaddleOCR fallback unavailable: %s", exc)
            self._paddle_ocr = None
        return self._paddle_ocr

    def extract_from_crop(
        self,
        crop_path: Path,
        page_number: int,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[str]:
        text, _ = self.extract_words_and_text_from_crop(crop_path, page_number, bbox)
        return text

    def extract_words_and_text_from_crop(
        self,
        crop_path: Path,
        page_number: int,
        bbox: Tuple[float, float, float, float],
    ) -> Tuple[Optional[str], Tuple[ExtractedWordBox, ...]]:
        if not crop_path.is_file():
            return None, ()

        img_w = 0.0
        img_h = 0.0
        try:
            pix = fitz.Pixmap(str(crop_path))
            img_w = float(pix.width)
            img_h = float(pix.height)
        except Exception:
            img_w = 0.0
            img_h = 0.0

        with self._paddle_lock:
            model = self._ensure_model_locked()
            if model is None:
                return None, ()
            try:
                predictions = list(model.predict(str(crop_path)))
                if not predictions:
                    return None, ()
                pred = predictions[0]
                raw = getattr(pred, "json", None)
                if callable(raw):
                    raw = raw()
                if not isinstance(raw, dict):
                    return None, ()
                res = raw.get("res", raw)
                if not isinstance(res, dict):
                    return None, ()
                texts = res.get("rec_texts") or []
                scores = res.get("rec_scores") or []
                rec_boxes = res.get("rec_boxes") or []
                dt_polys = res.get("dt_polys") or []

                bx0, by0, bx1, by1 = (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                )
                bw = max(1.0, bx1 - bx0)
                bh = max(1.0, by1 - by0)

                kept: List[str] = []
                extracted_words: List[ExtractedWordBox] = []
                for idx, txt in enumerate(texts):
                    score = float(scores[idx]) if idx < len(scores) else 1.0
                    cleaned = str(txt).strip()
                    if not cleaned or score < 0.40:
                        continue
                    kept.append(cleaned)

                    line_pdf_bbox: Optional[Tuple[float, float, float, float]] = None
                    if img_w > 0 and img_h > 0:
                        if idx < len(rec_boxes) and len(rec_boxes[idx]) == 4:
                            px0, py0, px1, py1 = (float(v) for v in rec_boxes[idx])
                            line_pdf_bbox = (
                                bx0 + (px0 / img_w) * bw,
                                by0 + (py0 / img_h) * bh,
                                bx0 + (px1 / img_w) * bw,
                                by0 + (py1 / img_h) * bh,
                            )
                        elif idx < len(dt_polys) and dt_polys[idx]:
                            pts = dt_polys[idx]
                            xs = [float(p[0]) for p in pts]
                            ys = [float(p[1]) for p in pts]
                            line_pdf_bbox = (
                                bx0 + (min(xs) / img_w) * bw,
                                by0 + (min(ys) / img_h) * bh,
                                bx0 + (max(xs) / img_w) * bw,
                                by0 + (max(ys) / img_h) * bh,
                            )

                    if line_pdf_bbox is not None:
                        extracted_words.extend(
                            synthesize_word_boxes_for_line(
                                cleaned, line_pdf_bbox, clip_bbox=bbox
                            )
                        )

                joined = reflow_ocr_lines("\n".join(kept))
                if not joined:
                    return None, ()
                if not extracted_words:
                    extracted_words = synthesize_word_boxes_for_line(
                        joined, bbox, clip_bbox=bbox
                    )
                return joined, tuple(extracted_words)
            except Exception as exc:
                logger.warning("PaddleOCR inference failed on %s: %s", crop_path, exc)
                return None, ()
