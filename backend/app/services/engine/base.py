from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Literal, Optional, Protocol

from app.services.languages import LanguageSpec


@dataclass(frozen=True)
class TranslationTaskInput:
    text: str
    source_language: LanguageSpec
    target_language: LanguageSpec
    crop_path: Optional[Path] = None
    max_parallel_chunks: int = 1
    context_text: str = ""
    mode: Literal["paragraph", "sentence", "word"] = "paragraph"
    focus_word: str = ""


@dataclass(frozen=True)
class EngineHealth:
    ok: bool
    model: str
    message: str


class TranslationEngine(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def is_configured(self) -> bool: ...

    async def ensure_ready(self) -> None: ...

    async def shutdown(self) -> None: ...

    async def health_check(self) -> EngineHealth: ...

    def stream_translate(
        self,
        task: TranslationTaskInput,
        *,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[str]: ...
