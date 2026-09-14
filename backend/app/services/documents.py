from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import fitz
from fastapi import UploadFile
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.errors import ApiError, ErrorCode


class StoredBlock(BaseModel):
    block_id: str
    page: int
    label: str = "text"
    bbox: List[float]
    confidence: float
    crop_filename: str


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    page_count: int
    size_bytes: int
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    blocks: List[StoredBlock] = Field(default_factory=list)


class DocumentStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()

    def document_dir(self, document_id: str) -> Path:
        try:
            safe_id = str(uuid.UUID(document_id))
        except ValueError as exc:
            raise ApiError(
                ErrorCode.DOCUMENT_NOT_FOUND, "Document not found."
            ) from exc
        return self.settings.data_dir / safe_id

    def source_pdf_path(self, document_id: str) -> Path:
        return self.document_dir(document_id) / "source.pdf"

    async def create_from_upload(self, upload: UploadFile) -> DocumentMetadata:
        filename = Path(upload.filename or "").name
        if not filename:
            raise ApiError(ErrorCode.INVALID_REQUEST, "A PDF filename is required.")

        document_id = str(uuid.uuid4())
        document_dir = self.document_dir(document_id)
        document_dir.mkdir(parents=True, exist_ok=False)
        destination = document_dir / "source.pdf"

        total_bytes = 0
        first_chunk = True
        try:
            with destination.open("wb") as output:
                while chunk := await upload.read(1024 * 1024):
                    if first_chunk and not chunk.startswith(b"%PDF-"):
                        raise ApiError(
                            ErrorCode.UNSUPPORTED_FILE,
                            "Only PDF files are supported.",
                        )
                    first_chunk = False
                    total_bytes += len(chunk)
                    if total_bytes > self.settings.max_upload_bytes:
                        raise ApiError(
                            ErrorCode.FILE_TOO_LARGE,
                            "The uploaded PDF exceeds the configured size limit.",
                        )
                    output.write(chunk)

            if total_bytes == 0 or first_chunk:
                raise ApiError(ErrorCode.UNSUPPORTED_FILE, "The PDF is empty.")

            try:
                with fitz.open(destination) as pdf:
                    if pdf.page_count < 1 or pdf.needs_pass:
                        raise ApiError(
                            ErrorCode.UNSUPPORTED_FILE,
                            "The PDF is encrypted or has no pages.",
                        )
                    page_count = pdf.page_count
            except ApiError:
                raise
            except Exception as exc:
                raise ApiError(
                    ErrorCode.UNSUPPORTED_FILE,
                    "The uploaded file is not a readable PDF.",
                ) from exc

            now = datetime.now(timezone.utc)
            metadata = DocumentMetadata(
                document_id=document_id,
                filename=filename,
                page_count=page_count,
                size_bytes=total_bytes,
                created_at=now,
                updated_at=now,
                expires_at=now + timedelta(seconds=self.settings.session_ttl_seconds),
            )
            self._write_metadata(metadata)
            return metadata
        except Exception:
            shutil.rmtree(document_dir, ignore_errors=True)
            raise
        finally:
            await upload.close()

    def read_metadata(self, document_id: str) -> DocumentMetadata:
        with self._lock:
            document_dir = self.document_dir(document_id)
            metadata_path = document_dir / "metadata.json"
            if not metadata_path.is_file():
                raise ApiError(ErrorCode.DOCUMENT_NOT_FOUND, "Document not found.")
            try:
                payload = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata = DocumentMetadata.model_validate(payload)
            except ValidationError as exc:
                raise ApiError(
                    ErrorCode.INTERNAL_ERROR, "Document metadata is invalid."
                ) from exc

            idle_seconds = time.time() - document_dir.stat().st_mtime
            if idle_seconds > self.settings.session_ttl_seconds:
                shutil.rmtree(document_dir, ignore_errors=True)
                raise ApiError(
                    ErrorCode.DOCUMENT_EXPIRED, "The document session has expired."
                )

            refreshed = metadata.model_copy(
                update={
                    "expires_at": datetime.now(timezone.utc)
                    + timedelta(seconds=self.settings.session_ttl_seconds)
                }
            )
            self._write_metadata(refreshed)
            return refreshed

    def replace_blocks_for_pages(
        self,
        document_id: str,
        pages: Iterable[int],
        blocks: Sequence[StoredBlock],
    ) -> DocumentMetadata:
        with self._lock:
            metadata = self.read_metadata(document_id)
            replaced_pages = set(pages)
            new_crop_filenames = {block.crop_filename for block in blocks}
            for old_block in metadata.blocks:
                if (
                    old_block.page in replaced_pages
                    and old_block.crop_filename not in new_crop_filenames
                ):
                    (self.document_dir(document_id) / old_block.crop_filename).unlink(
                        missing_ok=True
                    )
            retained = [
                block for block in metadata.blocks if block.page not in replaced_pages
            ]
            retained.extend(blocks)
            retained.sort(key=lambda item: (item.page, item.bbox[1], item.bbox[0]))
            now = datetime.now(timezone.utc)
            updated = metadata.model_copy(
                update={"blocks": retained, "updated_at": now}
            )
            self._write_metadata(updated)
            return updated

    def get_blocks(
        self, document_id: str, block_ids: Sequence[str]
    ) -> List[StoredBlock]:
        with self._lock:
            metadata = self.read_metadata(document_id)
            by_id = {block.block_id: block for block in metadata.blocks}
            requested = list(dict.fromkeys(block_ids))
            missing = [block_id for block_id in requested if block_id not in by_id]
            if missing:
                raise ApiError(
                    ErrorCode.BLOCK_NOT_FOUND,
                    "One or more blocks were not found.",
                    {"block_ids": missing},
                )
            return [by_id[block_id] for block_id in requested]

    def crop_path(self, document_id: str, block: StoredBlock) -> Path:
        path = self.document_dir(document_id) / block.crop_filename
        if not path.is_file():
            raise ApiError(
                ErrorCode.DOCUMENT_EXPIRED,
                "The block crop is no longer available.",
            )
        return path

    def cleanup_expired(self, now: Optional[float] = None) -> List[str]:
        current_time = time.time() if now is None else now
        removed: List[str] = []
        if not self.settings.data_dir.is_dir():
            return removed
        with self._lock:
            for entry in self.settings.data_dir.iterdir():
                if not entry.is_dir():
                    continue
                try:
                    if (
                        current_time - entry.stat().st_mtime
                        > self.settings.session_ttl_seconds
                    ):
                        shutil.rmtree(entry)
                        removed.append(entry.name)
                except FileNotFoundError:
                    continue
        return removed

    def _write_metadata(self, metadata: DocumentMetadata) -> None:
        document_dir = self.document_dir(metadata.document_id)
        document_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = document_dir / "metadata.json"
        temporary_path = document_dir / "metadata.json.tmp"
        temporary_path.write_text(
            json.dumps(metadata.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_path, metadata_path)
        os.utime(document_dir, None)
