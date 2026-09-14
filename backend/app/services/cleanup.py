from __future__ import annotations

import asyncio
import logging
from typing import Callable, Optional

from app.services.documents import DocumentStore


logger = logging.getLogger(__name__)


async def cleanup_loop(
    store: DocumentStore,
    interval_seconds: int,
    stop_event: asyncio.Event,
    on_remove: Optional[Callable[[str], None]] = None,
) -> None:
    while not stop_event.is_set():
        try:
            removed = store.cleanup_expired()
            if removed:
                if on_remove is not None:
                    for document_id in removed:
                        on_remove(document_id)
                logger.info("Removed %s expired document sessions", len(removed))
        except Exception:
            logger.exception("Failed to clean expired document sessions")

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            continue
