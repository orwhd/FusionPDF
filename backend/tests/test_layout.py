from __future__ import annotations

from pathlib import Path

import fitz
import paddleocr
import pytest

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services.layout import LayoutBlock, PaddleLayoutService


class FakeLayoutModel:
    def __init__(self, boxes):
        self.boxes = boxes

    def predict(self, *args, **kwargs):
        return [{"boxes": self.boxes}]


def _write_lines(path: Path, lines):
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    for text, y in lines:
        page.insert_text((72, y), text, fontsize=13)
    document.save(path)
    document.close()


def _line_boxes(path: Path):
    boxes = []
    with fitz.open(path) as document:
        for block in document[0].get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                boxes.append([float(value) for value in line["bbox"]])
    return boxes


def _service_with_boxes(monkeypatch, tmp_path: Path, boxes):
    service = PaddleLayoutService(
        Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    )
    monkeypatch.setattr(service, "_get_model", lambda: FakeLayoutModel(boxes))
    return service


def test_layout_model_initialization_failure_uses_contract_error(
    monkeypatch, tmp_path: Path
) -> None:
    class FailingLayoutDetection:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("model download failed")

    monkeypatch.setattr(paddleocr, "LayoutDetection", FailingLayoutDetection)
    service = PaddleLayoutService(
        Settings.from_env({"BACKEND_DATA_DIR": str(tmp_path / "data")})
    )

    with pytest.raises(ApiError) as error:
        service._get_model()

    assert error.value.code == ErrorCode.LAYOUT_MODEL_UNAVAILABLE
    assert error.value.status_code == 503


def test_abstract_and_captions_are_returned_as_text(monkeypatch, tmp_path: Path) -> None:
    pdf_path = tmp_path / "labels.pdf"
    _write_lines(
        pdf_path,
        [
            ("Body paragraph", 100),
            ("Abstract text", 140),
            ("Figure caption text", 180),
            ("Figure title text", 220),
            ("Section title", 260),
        ],
    )
    boxes = _line_boxes(pdf_path)
    model_boxes = [
        {"label": "text", "score": 0.95, "coordinate": boxes[0]},
        {"label": "abstract", "score": 0.94, "coordinate": boxes[1]},
        {"label": "figure_caption", "score": 0.93, "coordinate": boxes[2]},
        {"label": "figure_title", "score": 0.92, "coordinate": boxes[3]},
        {"label": "paragraph_title", "score": 0.99, "coordinate": boxes[4]},
    ]
    service = _service_with_boxes(monkeypatch, tmp_path, model_boxes)

    blocks = service.analyze(
        "00000000-0000-4000-8000-000000000000",
        pdf_path,
        [1],
        tmp_path,
    )

    assert len(blocks) == 4
    assert [block.label for block in blocks] == ["text"] * 4


def test_compact_bullet_list_merges_to_one_block(monkeypatch, tmp_path: Path) -> None:
    pdf_path = tmp_path / "bullets.pdf"
    _write_lines(
        pdf_path,
        [
            ("- First item", 100),
            ("- Second item", 120),
            ("- Third item", 140),
            ("- Fourth item", 160),
            ("- Fifth item", 180),
        ],
    )
    boxes = _line_boxes(pdf_path)
    service = _service_with_boxes(
        monkeypatch,
        tmp_path,
        [
            {"label": "text", "score": 0.9, "coordinate": bbox}
            for bbox in boxes
        ],
    )

    blocks = service.analyze(
        "00000000-0000-4000-8000-000000000000",
        pdf_path,
        [1],
        tmp_path,
    )

    assert isinstance(blocks[0], LayoutBlock)
    assert len(blocks) == 1
    assert blocks[0].bbox[1] <= boxes[0][1]
    assert blocks[0].bbox[3] >= boxes[-1][3]


def test_separate_body_paragraphs_remain_separate(monkeypatch, tmp_path: Path) -> None:
    pdf_path = tmp_path / "paragraphs.pdf"
    _write_lines(
        pdf_path,
        [
            ("First paragraph", 100),
            ("Second paragraph", 240),
        ],
    )
    boxes = _line_boxes(pdf_path)
    service = _service_with_boxes(
        monkeypatch,
        tmp_path,
        [
            {"label": "text", "score": 0.9, "coordinate": bbox}
            for bbox in boxes
        ],
    )

    blocks = service.analyze(
        "00000000-0000-4000-8000-000000000000",
        pdf_path,
        [1],
        tmp_path,
    )

    assert len(blocks) == 2


def test_bullets_do_not_merge_across_columns(monkeypatch, tmp_path: Path) -> None:
    pdf_path = tmp_path / "columns.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    lines = []
    for column_x, prefix in ((72, "L"), (330, "R")):
        for index in range(3):
            y = 100 + index * 20
            text = f"- {prefix}{index + 1}"
            page.insert_text((column_x, y), text, fontsize=13)
            lines.append((text, column_x, y))
    document.save(pdf_path)
    document.close()

    boxes = []
    with fitz.open(pdf_path) as document:
        for block in document[0].get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                boxes.append([float(value) for value in line["bbox"]])
    boxes.sort(key=lambda box: (box[1], box[0]))

    service = _service_with_boxes(
        monkeypatch,
        tmp_path,
        [
            {"label": "text", "score": 0.9, "coordinate": bbox}
            for bbox in boxes
        ],
    )

    blocks = service.analyze(
        "00000000-0000-4000-8000-000000000000",
        pdf_path,
        [1],
        tmp_path,
    )

    assert len(blocks) == 2
