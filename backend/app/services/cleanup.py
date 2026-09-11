from __future__ import annotations

import asyncio
import logging

from app.services.documents import DocumentStore


logger = logging.getLogger(__name__)


async def cleanup_loop(
    store: DocumentStore,
    interval_seconds: int,
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        try:
            removed = store.cleanup_expired()
            if removed:
                logger.info("Removed %s expired document sessions", removed)
        except Exception:
            logger.exception("Failed to clean expired document sessions")

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            continue
