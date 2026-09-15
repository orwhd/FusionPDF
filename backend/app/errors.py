from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional


class ErrorCode(str, Enum):
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_FILE = "unsupported_file"
    FILE_TOO_LARGE = "file_too_large"
    DOCUMENT_NOT_FOUND = "document_not_found"
    DOCUMENT_EXPIRED = "document_expired"
    INVALID_PAGE = "invalid_page"
    BLOCK_NOT_FOUND = "block_not_found"
    LAYOUT_MODEL_UNAVAILABLE = "layout_model_unavailable"
    LAYOUT_FAILED = "layout_failed"
    PROVIDER_NOT_CONFIGURED = "provider_not_configured"
    PROVIDER_TIMEOUT = "provider_timeout"
    PROVIDER_REQUEST_FAILED = "provider_request_failed"
    PROVIDER_OUTPUT_TRUNCATED = "provider_output_truncated"
    PROVIDER_EMPTY_CONTENT = "provider_empty_content"
    PROVIDER_INVALID_RESPONSE = "provider_invalid_response"
    INTERNAL_ERROR = "internal_error"


STATUS_BY_CODE: Dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.UNSUPPORTED_FILE: 415,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.DOCUMENT_NOT_FOUND: 404,
    ErrorCode.DOCUMENT_EXPIRED: 410,
    ErrorCode.INVALID_PAGE: 422,
    ErrorCode.BLOCK_NOT_FOUND: 404,
    ErrorCode.LAYOUT_MODEL_UNAVAILABLE: 503,
    ErrorCode.LAYOUT_FAILED: 502,
    ErrorCode.PROVIDER_NOT_CONFIGURED: 400,
    ErrorCode.PROVIDER_TIMEOUT: 504,
    ErrorCode.PROVIDER_REQUEST_FAILED: 502,
    ErrorCode.PROVIDER_OUTPUT_TRUNCATED: 502,
    ErrorCode.PROVIDER_EMPTY_CONTENT: 502,
    ErrorCode.PROVIDER_INVALID_RESPONSE: 502,
    ErrorCode.INTERNAL_ERROR: 500,
}


class ApiError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: Optional[Any] = None,
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details
        self.status_code = status_code or STATUS_BY_CODE[code]

    def payload(self) -> Dict[str, Any]:
        error: Dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
        }
        if self.details is not None:
            error["details"] = self.details
        return {"error": error}
