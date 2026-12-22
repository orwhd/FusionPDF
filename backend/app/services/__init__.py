from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.services.documents import DocumentStore
from app.services.layout import PaddleLayoutService
from app.services.ocr import HybridOcrFallbackExtractor
from app.services.translation import TranslationService


@dataclass
class Services:
    documents: DocumentStore
    layout: PaddleLayoutService
    translation: TranslationService
    ocr: Optional[HybridOcrFallbackExtractor] = None
