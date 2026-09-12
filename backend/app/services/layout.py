from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fitz

from app.config import Settings
from app.errors import ApiError, ErrorCode


@dataclass(frozen=True)
class LayoutBlock:
    block_id: str
    page: int
    label: str
    bbox: Tuple[float, float, float, float]
    confidence: float
    crop_filename: str


class PaddleLayoutService:
    """Locate paragraph text blocks and crop them without OCR or classification."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self._model_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def analyze(
        self,
        document_id: str,
        pdf_path: Path,
        page_numbers: Sequence[int],
        output_dir: Path,
    ) -> List[LayoutBlock]:
        if not page_numbers:
            return []

        model = self._get_model()
        temporary_pdf = self._create_subset_pdf(pdf_path, page_numbers, output_dir)
        try:
            try:
                with self._inference_lock:
                    predictions = list(
                        model.predict(
                            str(temporary_pdf),
                            batch_size=1,
                            layout_nms=True,
                            threshold=self.settings.layout_confidence_threshold,
                        )
                    )
            except Exception as exc:
                raise ApiError(
                    ErrorCode.LAYOUT_FAILED,
                    "Paddle layout analysis failed.",
                    str(exc),
                ) from exc

            blocks: List[LayoutBlock] = []
            with fitz.open(pdf_path) as pdf:
                for prediction_index, prediction in enumerate(predictions):
                    if prediction_index >= len(page_numbers):
                        break
                    page_number = page_numbers[prediction_index]
                    page = pdf[page_number - 1]
                    result = self._prediction_payload(prediction)
                    scale_x, scale_y = self._coordinate_scale(result, page)

                    for box in result.get("boxes", []):
                        label = str(box.get("label", "")).strip().lower()
                        if label != "text":
                            continue
                        bbox = self._scale_bbox(box.get("coordinate"), scale_x, scale_y)
                        bbox = self._pad_and_clip_bbox(bbox, page.rect)
                        if bbox is None:
                            continue

                        block_id = str(uuid.uuid4())
                        crop_filename = f"{block_id}.png"
                        crop_path = output_dir / crop_filename
                        page.get_pixmap(
                            clip=fitz.Rect(*bbox),
                            matrix=fitz.Matrix(
                                self.settings.crop_zoom, self.settings.crop_zoom
                            ),
                            alpha=False,
                        ).save(str(crop_path))
                        blocks.append(
                            LayoutBlock(
                                block_id=block_id,
                                page=page_number,
                                label="text",
                                bbox=bbox,
                                confidence=float(box.get("score", 0.0)),
                                crop_filename=crop_filename,
                            )
                        )

            os.utime(output_dir, None)
            return sorted(blocks, key=lambda item: (item.page, item.bbox[1], item.bbox[0]))
        finally:
            temporary_pdf.unlink(missing_ok=True)

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            try:
                from paddleocr import LayoutDetection

                try:
                    self._model = LayoutDetection(
                        model_name=self.settings.layout_model_name,
                        device=self.settings.layout_device,
                    )
                except TypeError:
                    self._model = LayoutDetection(
                        model_name=self.settings.layout_model_name
                    )
                return self._model
            except Exception as exc:
                raise ApiError(
                    ErrorCode.LAYOUT_MODEL_UNAVAILABLE,
                    "Paddle layout model could not be initialized.",
                    str(exc),
                ) from exc

    @staticmethod
    def _create_subset_pdf(
        pdf_path: Path, page_numbers: Sequence[int], output_dir: Path
    ) -> Path:
        subset_path = output_dir / f".layout-{uuid.uuid4()}.pdf"
        with fitz.open(pdf_path) as source, fitz.open() as subset:
            for page_number in page_numbers:
                subset.insert_pdf(source, from_page=page_number - 1, to_page=page_number - 1)
            subset.save(subset_path)
        return subset_path

    @staticmethod
    def _prediction_payload(prediction: Any) -> Dict[str, Any]:
        if isinstance(prediction, dict):
            payload = prediction.get("res", prediction)
            return payload if isinstance(payload, dict) else {}

        payload = getattr(prediction, "json", None)
        if callable(payload):
            payload = payload()
        if isinstance(payload, dict):
            nested = payload.get("res", payload)
            return nested if isinstance(nested, dict) else {}
        return {}

    @staticmethod
    def _coordinate_scale(
        result: Dict[str, Any], page: fitz.Page
    ) -> Tuple[float, float]:
        input_image = result.get("input_img")
        shape = getattr(input_image, "shape", None)
        if shape is not None and len(shape) >= 2 and shape[0] and shape[1]:
            return page.rect.width / float(shape[1]), page.rect.height / float(shape[0])
        return 1.0, 1.0

    def _scale_bbox(
        self, coordinate: Any, scale_x: float, scale_y: float
    ) -> Optional[Tuple[float, float, float, float]]:
        if not isinstance(coordinate, (list, tuple)) or len(coordinate) != 4:
            return None
        try:
            return (
                float(coordinate[0]) * scale_x,
                float(coordinate[1]) * scale_y,
                float(coordinate[2]) * scale_x,
                float(coordinate[3]) * scale_y,
            )
        except (TypeError, ValueError):
            return None

    def _pad_and_clip_bbox(
        self,
        bbox: Optional[Tuple[float, float, float, float]],
        page_rect: fitz.Rect,
    ) -> Optional[Tuple[float, float, float, float]]:
        if bbox is None:
            return None
        padding = self.settings.layout_box_padding
        x0 = max(page_rect.x0, min(bbox[0], bbox[2]) - padding)
        y0 = max(page_rect.y0, min(bbox[1], bbox[3]) - padding)
        x1 = min(page_rect.x1, max(bbox[0], bbox[2]) + padding)
        y1 = min(page_rect.y1, max(bbox[1], bbox[3]) + padding)
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            return None
        return (x0, y0, x1, y1)
