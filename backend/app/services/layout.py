from __future__ import annotations

import os
import re
import statistics
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import fitz

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services.extractor import BlockExtractor, ExtractedWordBox


@dataclass(frozen=True)
class LayoutBlock:
    block_id: str
    page: int
    label: str
    bbox: Tuple[float, float, float, float]
    confidence: float
    crop_filename: Optional[str] = None
    text: str = ""
    extraction_mode: str = "native_text"
    detected_language: str = "en"
    fallback_reason: Optional[str] = None
    words: Tuple[ExtractedWordBox, ...] = ()


@dataclass(frozen=True)
class _LayoutRegion:
    page: int
    label: str
    bbox: Tuple[float, float, float, float]
    confidence: float
    text: str


TRANSLATABLE_LABELS = {
    "text",
    "abstract",
    "figure_caption",
    "figure_title",
}
LIST_MARKER_RE = re.compile(
    r"^(?:[•●○▪▫‣·*\-–—]|\(?\d{1,3}[.)]|[A-Za-z][.)])\s+"
)


class PaddleLayoutService:
    """Locate paragraph text blocks and extract native text (with fallback hooks)."""

    def __init__(
        self,
        settings: Settings,
        extractor: Optional[BlockExtractor] = None,
    ) -> None:
        self.settings = settings
        # Keep /locate fast (~1.5s): blocks without native PDF text save PNG crops and
        # lazily run OCR on P0 hover or asynchronous P1 page prefetch inside the scheduler.
        self.extractor = extractor or BlockExtractor()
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

            regions: List[_LayoutRegion] = []
            with fitz.open(pdf_path) as pdf:
                for prediction_index, prediction in enumerate(predictions):
                    if prediction_index >= len(page_numbers):
                        break
                    page_number = page_numbers[prediction_index]
                    page = pdf[page_number - 1]
                    result = self._prediction_payload(prediction)
                    scale_x, scale_y = self._coordinate_scale(result, page)

                    for box in result.get("boxes", []):
                        source_label = str(box.get("label", "")).strip().lower()
                        if source_label not in TRANSLATABLE_LABELS:
                            continue
                        bbox = self._scale_bbox(
                            box.get("coordinate"), scale_x, scale_y
                        )
                        bbox = self._pad_and_clip_bbox(bbox, page.rect)
                        if bbox is None:
                            continue
                        regions.append(
                            _LayoutRegion(
                                page=page_number,
                                label=source_label,
                                bbox=bbox,
                                confidence=float(box.get("score", 0.0)),
                                text=page.get_text("text", clip=fitz.Rect(*bbox)).strip(),
                            )
                        )

                merged_regions = self._merge_compact_list_regions(regions)
                blocks = self._materialize_blocks(pdf, merged_regions, output_dir)

            os.utime(output_dir, None)
            return sorted(
                blocks, key=lambda item: (item.page, item.bbox[1], item.bbox[0])
            )
        finally:
            temporary_pdf.unlink(missing_ok=True)

    def _materialize_blocks(
        self,
        pdf: fitz.Document,
        regions: Sequence[_LayoutRegion],
        output_dir: Path,
    ) -> List[LayoutBlock]:
        blocks: List[LayoutBlock] = []
        for region in regions:
            page = pdf[region.page - 1]
            block_id = str(uuid.uuid4())
            extracted = self.extractor.extract_from_page(page, region.bbox)
            crop_filename: Optional[str] = None
            crop_path: Optional[Path] = None

            if extracted.mode == "needs_fallback":
                crop_filename = f"{block_id}.png"
                crop_path = output_dir / crop_filename
                page.get_pixmap(
                    clip=fitz.Rect(*region.bbox),
                    matrix=fitz.Matrix(
                        self.settings.crop_zoom, self.settings.crop_zoom
                    ),
                    alpha=False,
                ).save(str(crop_path))
                extracted = self.extractor.resolve_fallback_if_available(
                    extracted,
                    crop_path=crop_path,
                    page_number=region.page,
                    bbox=region.bbox,
                )
                if (
                    extracted.mode == "needs_fallback"
                    and self.extractor.fallback_extractor is not None
                ):
                    # Both native text layer and OCR confirmed zero text (decorative graphic):
                    # remove unused crop and omit empty target hitbox.
                    crop_path.unlink(missing_ok=True)
                    continue

            blocks.append(
                LayoutBlock(
                    block_id=block_id,
                    page=region.page,
                    label="text",
                    bbox=region.bbox,
                    confidence=region.confidence,
                    crop_filename=crop_filename,
                    text=extracted.text,
                    extraction_mode=extracted.mode,
                    detected_language=extracted.detected_language,
                    fallback_reason=extracted.fallback_reason,
                    words=extracted.words,
                )
            )
        return blocks

    def _merge_compact_list_regions(
        self, regions: Sequence[_LayoutRegion]
    ) -> List[_LayoutRegion]:
        text_regions = [region for region in regions if region.label == "text"]
        passthrough = [region for region in regions if region.label != "text"]
        merged_text: List[_LayoutRegion] = []
        active_groups: List[List[_LayoutRegion]] = []

        for region in sorted(
            text_regions, key=lambda item: (item.page, item.bbox[1], item.bbox[0])
        ):
            if self._is_bullet_text(region.text):
                active_group = next(
                    (
                        group
                        for group in active_groups
                        if self._can_merge_list_regions(group[-1], region)
                    ),
                    None,
                )
                if active_group is not None:
                    active_group.append(region)
                else:
                    active_groups.append([region])
                continue

            closed_groups = [
                group
                for group in active_groups
                if self._same_column(group[-1], region)
                and region.bbox[1] >= group[-1].bbox[3]
            ]
            for group in closed_groups:
                merged_text.append(self._merge_region_group(group))
                active_groups.remove(group)
            passthrough.append(region)

        merged_text.extend(
            self._merge_region_group(group) for group in active_groups
        )

        return sorted(
            [*passthrough, *merged_text],
            key=lambda item: (item.page, item.bbox[1], item.bbox[0]),
        )

    def _can_merge_list_regions(
        self, previous: _LayoutRegion, candidate: _LayoutRegion
    ) -> bool:
        if previous.page != candidate.page:
            return False
        if not self._is_bullet_text(previous.text) or not self._is_bullet_text(
            candidate.text
        ):
            return False

        previous_height = previous.bbox[3] - previous.bbox[1]
        candidate_height = candidate.bbox[3] - candidate.bbox[1]
        if previous_height <= 0 or candidate_height <= 0:
            return False
        height_ratio = candidate_height / previous_height
        if height_ratio < 0.65 or height_ratio > 1.5:
            return False

        if not self._same_column(previous, candidate):
            return False

        gap = candidate.bbox[1] - previous.bbox[3]
        maximum_gap = max(8.0, max(previous_height, candidate_height) * 0.8)
        return -2.0 <= gap <= maximum_gap

    @staticmethod
    def _same_column(
        previous: _LayoutRegion, candidate: _LayoutRegion
    ) -> bool:
        previous_height = previous.bbox[3] - previous.bbox[1]
        left_delta = abs(candidate.bbox[0] - previous.bbox[0])
        if left_delta > max(8.0, previous_height * 0.6):
            return False

        overlap = max(
            0.0,
            min(previous.bbox[2], candidate.bbox[2])
            - max(previous.bbox[0], candidate.bbox[0]),
        )
        minimum_width = min(
            previous.bbox[2] - previous.bbox[0],
            candidate.bbox[2] - candidate.bbox[0],
        )
        return minimum_width > 0 and overlap / minimum_width >= 0.6

    @staticmethod
    def _is_bullet_text(text: str) -> bool:
        first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
        return bool(first_line and LIST_MARKER_RE.match(first_line))

    @staticmethod
    def _merge_region_group(regions: Sequence[_LayoutRegion]) -> _LayoutRegion:
        bbox = (
            min(region.bbox[0] for region in regions),
            min(region.bbox[1] for region in regions),
            max(region.bbox[2] for region in regions),
            max(region.bbox[3] for region in regions),
        )
        return _LayoutRegion(
            page=regions[0].page,
            label="text",
            bbox=bbox,
            confidence=statistics.fmean(region.confidence for region in regions),
            text="\n".join(region.text for region in regions if region.text),
        )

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
                subset.insert_pdf(
                    source, from_page=page_number - 1, to_page=page_number - 1
                )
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
            return (
                page.rect.width / float(shape[1]),
                page.rect.height / float(shape[0]),
            )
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
