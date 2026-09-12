from __future__ import annotations

from pathlib import Path

import paddleocr
import pytest

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services.layout import PaddleLayoutService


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
