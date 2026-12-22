from __future__ import annotations

import io
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import fitz
from PIL import Image, ImageOps, UnidentifiedImageError

from app.errors import ApiError, ErrorCode
from app.services.extractor import ExtractedWordBox, synthesize_word_boxes_for_line


logger = logging.getLogger(__name__)

_BULLET_LINE_RE = re.compile(r"^(?:[•●○▪▫‣·*\-–—]|\(?\d{1,3}[.)]|[A-Za-z][.)])\s+")
_HYPHEN_WRAP_RE = re.compile(r"[A-Za-z\u00C0-\u024F]-$")
_LOWER_START_RE = re.compile(r"^[a-z\u00DF-\u024F]")
_MAX_OCR_IMAGE_SIDE = 2400
_OCR_EDGE_PADDING = 24


@dataclass(frozen=True)
class OcrWordBox:
    text: str
    bbox: Tuple[float, float, float, float]


@dataclass(frozen=True)
class OcrLineBox:
    text: str
    bbox: Tuple[float, float, float, float]
    score: float
    words: Tuple[OcrWordBox, ...] = ()


@dataclass(frozen=True)
class ImageOcrResult:
    engine: str
    image_width: int
    image_height: int
    text: str
    lines: Tuple[OcrLineBox, ...] = ()
    words: Tuple[OcrWordBox, ...] = ()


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


def _poly_to_bbox(poly: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _sort_lines_reading_order(lines: List[OcrLineBox]) -> List[OcrLineBox]:
    if len(lines) <= 1:
        return lines
    heights = sorted(max(1.0, ln.bbox[3] - ln.bbox[1]) for ln in lines)
    median_h = heights[len(heights) // 2]
    row_bucket = max(4.0, median_h * 0.5)
    return sorted(lines, key=lambda ln: (round(ln.bbox[1] / row_bucket), ln.bbox[0]))


class HybridOcrFallbackExtractor:
    """Lightweight offline OCR extractor using RapidOCR (ONNX) with optional PaddleOCR fallback."""

    def __init__(self, device: str = "cpu", backend: str = "auto") -> None:
        self.device = device
        self.backend = (backend or "auto").strip().lower()
        self._rapid_ocr: Any = None
        self._paddle_ocr: Any = None
        self._lock = threading.Lock()

    def warmup(self) -> None:
        with self._lock:
            self._resolve_engine_locked()

    def _ensure_rapid_locked(self) -> Any:
        if self._rapid_ocr is not None:
            return self._rapid_ocr
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid_ocr = RapidOCR()
        except Exception as exc:
            logger.warning("RapidOCR unavailable: %s", exc)
            self._rapid_ocr = None
        return self._rapid_ocr

    def _ensure_paddle_locked(self) -> Any:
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

    def _resolve_engine_locked(self) -> Tuple[Optional[str], Any]:
        if self.backend == "paddleocr":
            paddle = self._ensure_paddle_locked()
            return ("paddleocr", paddle) if paddle is not None else (None, None)
        if self.backend == "rapidocr":
            rapid = self._ensure_rapid_locked()
            return ("rapidocr", rapid) if rapid is not None else (None, None)

        rapid = self._ensure_rapid_locked()
        if rapid is not None:
            return ("rapidocr", rapid)
        paddle = self._ensure_paddle_locked()
        if paddle is not None:
            return ("paddleocr", paddle)
        return (None, None)

    def _prepare_image(
        self,
        image_bytes: bytes,
        crop: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[bytes, int, int, float, float, int]:
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                normalized = ImageOps.exif_transpose(img)
                if normalized.mode not in ("RGB", "RGBA"):
                    normalized = normalized.convert("RGB")
                elif normalized.mode == "RGBA":
                    bg = Image.new("RGB", normalized.size, (255, 255, 255))
                    bg.paste(normalized, mask=normalized.split()[3])
                    normalized = bg

                orig_w, orig_h = normalized.size
                if orig_w < 2 or orig_h < 2:
                    raise ApiError(
                        ErrorCode.INVALID_REQUEST,
                        "Image dimensions are too small for OCR.",
                    )

                if crop is not None:
                    cx, cy, cw, ch = crop
                    x0 = max(0, min(orig_w - 1, int(round(cx))))
                    y0 = max(0, min(orig_h - 1, int(round(cy))))
                    x1 = max(x0, min(orig_w, int(round(cx + cw))))
                    y1 = max(y0, min(orig_h, int(round(cy + ch))))
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        raise ApiError(
                            ErrorCode.INVALID_REQUEST,
                            "Requested OCR crop region is empty or outside the image.",
                        )
                    normalized = normalized.crop((x0, y0, x1, y1))

                crop_w, crop_h = normalized.size
                scale_x = 1.0
                scale_y = 1.0
                max_side = max(crop_w, crop_h)
                if max_side > _MAX_OCR_IMAGE_SIDE:
                    ratio = _MAX_OCR_IMAGE_SIDE / float(max_side)
                    new_w = max(2, int(round(crop_w * ratio)))
                    new_h = max(2, int(round(crop_h * ratio)))
                    scale_x = crop_w / float(new_w)
                    scale_y = crop_h / float(new_h)
                    normalized = normalized.resize(
                        (new_w, new_h), Image.Resampling.LANCZOS
                    )

                pad_px = _OCR_EDGE_PADDING
                if pad_px > 0:
                    pad_color = normalized.getpixel((0, 0))
                    normalized = ImageOps.expand(normalized, border=pad_px, fill=pad_color)

                buf = io.BytesIO()
                normalized.save(buf, format="PNG")
                return buf.getvalue(), crop_w, crop_h, scale_x, scale_y, pad_px
        except ApiError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "Invalid or unsupported image payload for OCR.",
                str(exc),
            ) from exc

    def _run_rapidocr_on_png(
        self,
        model: Any,
        png_bytes: bytes,
        out_w: int,
        out_h: int,
        scale_x: float,
        scale_y: float,
        min_score: float,
        pad_px: int = 0,
    ) -> Tuple[List[OcrLineBox], List[OcrWordBox]]:
        raw_result, _ = model(png_bytes)
        if not raw_result:
            return [], []

        clip_rect = (0.0, 0.0, float(out_w), float(out_h))
        lines: List[OcrLineBox] = []
        for item in raw_result:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            poly, txt, score_raw = item[0], item[1], item[2]
            cleaned = str(txt or "").strip()
            score = float(score_raw) if score_raw is not None else 1.0
            if not cleaned or score < min_score or not poly:
                continue
            bx0, by0, bx1, by1 = _poly_to_bbox(poly)
            line_bbox = (
                max(0.0, min(float(out_w), (bx0 - pad_px) * scale_x)),
                max(0.0, min(float(out_h), (by0 - pad_px) * scale_y)),
                max(0.0, min(float(out_w), (bx1 - pad_px) * scale_x)),
                max(0.0, min(float(out_h), (by1 - pad_px) * scale_y)),
            )
            if line_bbox[2] - line_bbox[0] < 1.0 or line_bbox[3] - line_bbox[1] < 1.0:
                continue
            synth_words = synthesize_word_boxes_for_line(
                cleaned, line_bbox, clip_bbox=clip_rect
            )
            ocr_words = tuple(OcrWordBox(text=w.text, bbox=w.bbox) for w in synth_words)
            lines.append(
                OcrLineBox(text=cleaned, bbox=line_bbox, score=score, words=ocr_words)
            )

        sorted_lines = _sort_lines_reading_order(lines)
        all_words: List[OcrWordBox] = []
        for ln in sorted_lines:
            all_words.extend(ln.words)
        return sorted_lines, all_words

    def _run_paddleocr_on_png(
        self,
        model: Any,
        png_bytes: bytes,
        out_w: int,
        out_h: int,
        scale_x: float,
        scale_y: float,
        min_score: float,
        pad_px: int = 0,
    ) -> Tuple[List[OcrLineBox], List[OcrWordBox]]:
        import numpy as np

        with Image.open(io.BytesIO(png_bytes)) as img:
            arr = np.array(img.convert("RGB"))

        predictions = list(model.predict(arr))
        if not predictions:
            return [], []
        pred = predictions[0]
        raw = getattr(pred, "json", None)
        if callable(raw):
            raw = raw()
        if not isinstance(raw, dict):
            return [], []
        res = raw.get("res", raw)
        if not isinstance(res, dict):
            return [], []

        texts = res.get("rec_texts") or []
        scores = res.get("rec_scores") or []
        rec_boxes = res.get("rec_boxes") or []
        dt_polys = res.get("dt_polys") or []

        clip_rect = (0.0, 0.0, float(out_w), float(out_h))
        lines: List[OcrLineBox] = []
        for idx, txt in enumerate(texts):
            score = float(scores[idx]) if idx < len(scores) else 1.0
            cleaned = str(txt or "").strip()
            if not cleaned or score < min_score:
                continue

            line_bbox: Optional[Tuple[float, float, float, float]] = None
            if idx < len(rec_boxes) and len(rec_boxes[idx]) == 4:
                px0, py0, px1, py1 = (float(v) for v in rec_boxes[idx])
                line_bbox = (
                    max(0.0, min(float(out_w), (px0 - pad_px) * scale_x)),
                    max(0.0, min(float(out_h), (py0 - pad_px) * scale_y)),
                    max(0.0, min(float(out_w), (px1 - pad_px) * scale_x)),
                    max(0.0, min(float(out_h), (py1 - pad_px) * scale_y)),
                )
            elif idx < len(dt_polys) and dt_polys[idx]:
                bx0, by0, bx1, by1 = _poly_to_bbox(dt_polys[idx])
                line_bbox = (
                    max(0.0, min(float(out_w), (bx0 - pad_px) * scale_x)),
                    max(0.0, min(float(out_h), (by0 - pad_px) * scale_y)),
                    max(0.0, min(float(out_w), (bx1 - pad_px) * scale_x)),
                    max(0.0, min(float(out_h), (by1 - pad_px) * scale_y)),
                )

            if line_bbox is None:
                continue
            synth_words = synthesize_word_boxes_for_line(
                cleaned, line_bbox, clip_bbox=clip_rect
            )
            ocr_words = tuple(OcrWordBox(text=w.text, bbox=w.bbox) for w in synth_words)
            lines.append(
                OcrLineBox(text=cleaned, bbox=line_bbox, score=score, words=ocr_words)
            )

        sorted_lines = _sort_lines_reading_order(lines)
        all_words: List[OcrWordBox] = []
        for ln in sorted_lines:
            all_words.extend(ln.words)
        return sorted_lines, all_words

    def extract_from_image_bytes(
        self,
        image_bytes: bytes,
        *,
        crop: Optional[Tuple[float, float, float, float]] = None,
        min_score: float = 0.40,
    ) -> ImageOcrResult:
        if not image_bytes:
            raise ApiError(ErrorCode.INVALID_REQUEST, "Image payload is empty.")

        png_bytes, out_w, out_h, scale_x, scale_y, pad_px = self._prepare_image(
            image_bytes, crop=crop
        )

        with self._lock:
            engine_name, model = self._resolve_engine_locked()
            if engine_name is None or model is None:
                raise ApiError(
                    ErrorCode.LAYOUT_MODEL_UNAVAILABLE,
                    "No local OCR backend is available. Install rapidocr-onnxruntime.",
                )

            if engine_name == "rapidocr":
                lines, words = self._run_rapidocr_on_png(
                    model, png_bytes, out_w, out_h, scale_x, scale_y, min_score, pad_px
                )
            else:
                lines, words = self._run_paddleocr_on_png(
                    model, png_bytes, out_w, out_h, scale_x, scale_y, min_score, pad_px
                )

        joined = reflow_ocr_lines("\n".join(ln.text for ln in lines))
        return ImageOcrResult(
            engine=engine_name,
            image_width=out_w,
            image_height=out_h,
            text=joined,
            lines=tuple(lines),
            words=tuple(words),
        )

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

        try:
            image_bytes = crop_path.read_bytes()
            result = self.extract_from_image_bytes(image_bytes)
        except ApiError:
            return None, ()
        except Exception as exc:
            logger.warning("OCR inference failed on %s: %s", crop_path, exc)
            return None, ()

        if not result.text:
            return None, ()

        bx0, by0, bx1, by1 = (
            float(bbox[0]),
            float(bbox[1]),
            float(bbox[2]),
            float(bbox[3]),
        )
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)
        img_w = max(1.0, float(result.image_width))
        img_h = max(1.0, float(result.image_height))

        extracted_words: List[ExtractedWordBox] = []
        for word in result.words:
            wx0, wy0, wx1, wy1 = word.bbox
            extracted_words.append(
                ExtractedWordBox(
                    text=word.text,
                    bbox=(
                        bx0 + (wx0 / img_w) * bw,
                        by0 + (wy0 / img_h) * bh,
                        bx0 + (wx1 / img_w) * bw,
                        by0 + (wy1 / img_h) * bh,
                    ),
                )
            )
        if not extracted_words:
            extracted_words = synthesize_word_boxes_for_line(
                result.text, bbox, clip_bbox=bbox
            )
        return result.text, tuple(extracted_words)
