from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional, Tuple

from pydantic import AnyHttpUrl, BaseModel, Field


class ProviderConfig(BaseModel):
    base_url: Optional[AnyHttpUrl] = None
    api_key: Optional[str] = Field(default=None, min_length=1, max_length=8192)
    model: Optional[str] = Field(default=None, min_length=1, max_length=256)
    timeout_seconds: Optional[float] = Field(default=None, gt=0, le=600)
    reasoning_enabled: Optional[bool] = False
    reasoning_effort: Optional[Literal["low", "high", "max"]] = "low"


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    size_bytes: int
    created_at: datetime
    expires_at: datetime


class LayoutRequest(BaseModel):
    pages: List[int] = Field(min_length=1, max_length=20)


class TextBlock(BaseModel):
    block_id: str
    page: int
    label: Literal["text"] = "text"
    bbox: Tuple[float, float, float, float]
    confidence: float


class LayoutResponse(BaseModel):
    document_id: str
    page_count: int
    blocks: List[TextBlock]


class TranslationRequest(BaseModel):
    block_ids: List[str] = Field(min_length=1, max_length=50)
    target_language: str = Field(min_length=1, max_length=128)
    source_language: str = Field(default="auto", min_length=1, max_length=128)
    provider: Optional[ProviderConfig] = None


class TranslationItem(BaseModel):
    block_id: str
    text: str


class TranslationResponse(BaseModel):
    document_id: str
    target_language: str
    translations: List[TranslationItem]


class ProviderTestRequest(BaseModel):
    provider: Optional[ProviderConfig] = None


class ProviderTestResponse(BaseModel):
    ok: bool
    model: str
    message: str
    supports_reasoning: bool
    supports_reasoning_effort: bool
    reasoning_effort_values: List[Literal["low", "high", "max"]]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    layout_backend: Literal["paddleocr"] = "paddleocr"
    translation_configured: bool
