from __future__ import annotations

import asyncio
import io
import os
import time
from pathlib import Path

import pytest
from starlette.datastructures import UploadFile

from app.config import Settings
from app.errors import ApiError, ErrorCode
from app.services.documents import DocumentStore


def create_document(store: DocumentStore, pdf_bytes: bytes):
    upload = UploadFile(filename="paper.pdf", file=io.BytesIO(pdf_bytes))
    return asyncio.run(store.create_from_upload(upload))


def test_inactive_session_expires(tmp_path: Path, pdf_bytes: bytes) -> None:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "SESSION_TTL_SECONDS": "30",
        }
    )
    store = DocumentStore(settings)
    metadata = create_document(store, pdf_bytes)
    document_dir = store.document_dir(metadata.document_id)
    stale_time = time.time() - 31
    os.utime(document_dir, (stale_time, stale_time))

    with pytest.raises(ApiError) as error:
        store.read_metadata(metadata.document_id)

    assert error.value.code == ErrorCode.DOCUMENT_EXPIRED


def test_active_session_refreshes_idle_window(tmp_path: Path, pdf_bytes: bytes) -> None:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(tmp_path / "data"),
            "SESSION_TTL_SECONDS": "30",
        }
    )
    store = DocumentStore(settings)
    metadata = create_document(store, pdf_bytes)
    document_dir = store.document_dir(metadata.document_id)
    previous_access = time.time() - 20
    os.utime(document_dir, (previous_access, previous_access))

    refreshed = store.read_metadata(metadata.document_id)

    assert refreshed.expires_at > metadata.expires_at
    assert time.time() - document_dir.stat().st_mtime < 2
