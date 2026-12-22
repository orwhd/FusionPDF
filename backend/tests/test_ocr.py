from __future__ import annotations

import base64
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.ocr import HybridOcrFallbackExtractor


def _render_test_png(lines: list[str], width: int = 520, height: int = 180) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    y = 48
    for line in lines:
        page.insert_text((28, y), line, fontsize=18)
        y += 34
    png_bytes = page.get_pixmap(dpi=144).tobytes("png")
    doc.close()
    return png_bytes


def test_rapidocr_extracts_image_text_and_word_boxes() -> None:
    png_bytes = _render_test_png(["RapidOCR extracts text", "from webpage images."])
    extractor = HybridOcrFallbackExtractor(backend="rapidocr")
    result = extractor.extract_from_image_bytes(png_bytes)

    assert result.engine == "rapidocr"
    assert result.image_width > 0
    assert result.image_height > 0
    assert "RapidOCR" in result.text
    assert len(result.words) >= 4
    for word in result.words:
        x0, y0, x1, y1 = word.bbox
        assert 0.0 <= x0 < x1 <= float(result.image_width)
        assert 0.0 <= y0 < y1 <= float(result.image_height)


def test_rapidocr_edge_padding_preserves_tight_punctuation_line() -> None:
    png_bytes = _render_test_png(
        [
            "See Fig. 2 (e.g. lr=0.01) for pre-trained attention weights;",
            "linear projections reduce memory overhead.",
        ],
        width=600,
        height=120,
    )
    extractor = HybridOcrFallbackExtractor(backend="rapidocr")
    result = extractor.extract_from_image_bytes(png_bytes)

    assert "Fig" in result.text
    assert "pre-trained" in result.text
    assert "projections" in result.text


def test_rapidocr_scanned_crop_fallback_recovers_pdf_bbox(tmp_path: Path) -> None:
    png_bytes = _render_test_png(["Scanned figure caption"])
    crop_path = tmp_path / "crop.png"
    crop_path.write_bytes(png_bytes)

    extractor = HybridOcrFallbackExtractor(backend="rapidocr")
    text, words = extractor.extract_words_and_text_from_crop(
        crop_path, page_number=1, bbox=(50.0, 100.0, 350.0, 200.0)
    )

    assert text is not None
    assert "Scanned" in text
    assert len(words) >= 2
    for word in words:
        x0, y0, x1, y1 = word.bbox
        assert 50.0 <= x0 < x1 <= 350.0
        assert 100.0 <= y0 < y1 <= 200.0


def test_web_ocr_endpoint_base64_crop_and_ssrf_guard(tmp_path: Path) -> None:
    png_bytes = _render_test_png(["Top line text", "Bottom line text"], width=520, height=220)
    b64_data = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    pix = fitz.Pixmap(png_bytes)
    img_w, img_h = pix.width, pix.height

    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "ENABLE_PAGE_PREFETCH": "false",
            "OCR_BACKEND": "rapidocr",
        }
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v2/web/ocr",
            json={
                "image_base64": b64_data,
                "crop": {
                    "x": 0,
                    "y": 0,
                    "width": img_w,
                    "height": img_h // 2,
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["engine"] == "rapidocr"
        assert body["image_width"] == img_w
        assert body["image_height"] == img_h // 2
        assert "Top" in body["text"]
        assert len(body["words"]) >= 2

        empty_resp = client.post("/api/v2/web/ocr", json={})
        assert empty_resp.status_code == 400
        assert empty_resp.json()["error"]["code"] == "invalid_request"

        ssrf_local = client.post(
            "/api/v2/web/ocr",
            json={"image_url": "http://127.0.0.1:18100/api/v1/health"},
        )
        assert ssrf_local.status_code == 400
        assert ssrf_local.json()["error"]["code"] == "invalid_request"

        ssrf_scheme = client.post(
            "/api/v2/web/ocr",
            json={"image_url": "file:///etc/passwd"},
        )
        assert ssrf_scheme.status_code == 400
        assert ssrf_scheme.json()["error"]["code"] == "invalid_request"
