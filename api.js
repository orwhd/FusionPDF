export const DEFAULT_API_BASE_URL = "http://127.0.0.1:18100/api/v1";

function resolveRuntimeApiBaseUrl() {
  if (globalThis.FUSIONPDF_API_BASE_URL) {
    return globalThis.FUSIONPDF_API_BASE_URL;
  }
  const search = globalThis.location?.search;
  if (typeof search === "string" && search) {
    const override = new URLSearchParams(search).get("apiBase");
    if (override) {
      try {
        const parsed = new URL(override);
        if (
          (parsed.protocol === "http:" || parsed.protocol === "https:") &&
          (parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost")
        ) {
          return parsed.toString().replace(/\/+$/, "");
        }
      } catch {
        // Ignore malformed apiBase query values.
      }
    }
  }
  return DEFAULT_API_BASE_URL;
}

const DEFAULT_TIMEOUT_MS = 120000;
const DEFAULT_ERROR_CODE = "internal_error";

export class ApiError extends Error {
  constructor(code = DEFAULT_ERROR_CODE, message = "Unexpected API error.", details, status = 0) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.details = details;
    this.status = status;
  }
}

export class FusionPdfApi {
  constructor({
    baseUrl = resolveRuntimeApiBaseUrl(),
    fetchImpl = globalThis.fetch?.bind(globalThis),
  } = {}) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.fetchImpl = fetchImpl;
  }

  get v2BaseUrl() {
    if (this.baseUrl.endsWith("/api/v1")) {
      return `${this.baseUrl.slice(0, -7)}/api/v2`;
    }
    if (this.baseUrl.endsWith("/v1")) {
      return `${this.baseUrl.slice(0, -3)}/v2`;
    }
    return `${this.baseUrl}/v2`;
  }

  getHealth({ signal, timeoutMs = 5000 } = {}) {
    return this.#request("/health", { method: "GET", signal, timeoutMs });
  }

  uploadDocument(file, { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
    if (!file || typeof file.arrayBuffer !== "function") {
      return Promise.reject(new ApiError("invalid_request", "A PDF file is required."));
    }

    const formData = new FormData();
    formData.append("file", file, file.name || "document.pdf");
    return this.#request("/documents", {
      method: "POST",
      body: formData,
      signal,
      timeoutMs,
    });
  }

  locateTextBlocks(documentId, pages, { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
    return this.#request(`/documents/${encodeURIComponent(documentId)}/text-blocks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pages }),
      signal,
      timeoutMs,
    });
  }

  locateInteractiveBlocks(documentId, pages, { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
    return this.#request(
      `/documents/${encodeURIComponent(documentId)}/text-blocks`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pages }),
        signal,
        timeoutMs,
      },
      this.v2BaseUrl,
    );
  }

  translateTextBlocks(
    documentId,
    { blockIds, targetLanguage, sourceLanguage = "auto", provider },
    { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {},
  ) {
    const payload = {
      block_ids: blockIds,
      target_language: targetLanguage,
      source_language: sourceLanguage,
    };

    if (provider) {
      payload.provider = provider;
    }

    return this.#request(`/documents/${encodeURIComponent(documentId)}/translations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
      timeoutMs,
    });
  }

  translateContextual(
    documentId,
    {
      blockIds,
      targetLanguage,
      sourceLanguage = "auto",
      mode = "paragraph",
      word = null,
      provider,
    },
    { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {},
  ) {
    const payload = {
      block_ids: blockIds,
      target_language: targetLanguage,
      source_language: sourceLanguage,
      mode,
    };

    if (mode === "word" && word) {
      payload.word = word;
    }
    if (provider) {
      payload.provider = provider;
    }

    return this.#request(
      `/documents/${encodeURIComponent(documentId)}/translations`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
        timeoutMs,
      },
      this.v2BaseUrl,
    );
  }

  testProvider(provider, { signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
    return this.#request("/providers/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: provider || null }),
      signal,
      timeoutMs,
    });
  }

  async #request(path, { method, headers, body, signal, timeoutMs }, baseUrlOverride = this.baseUrl) {
    if (!this.fetchImpl) {
      throw new ApiError("backend_unreachable", "Fetch is unavailable in this environment.");
    }

    const controller = new AbortController();
    let timedOut = false;
    const timeoutId = globalThis.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);

    const abortFromCaller = () => controller.abort();
    signal?.addEventListener("abort", abortFromCaller, { once: true });

    try {
      const response = await this.fetchImpl(`${baseUrlOverride}${path}`, {
        method,
        headers,
        body,
        signal: controller.signal,
      });
      const payload = await readResponsePayload(response);

      if (!response.ok) {
        throw createResponseError(response.status, payload);
      }

      return payload;
    } catch (error) {
      if (error instanceof ApiError) {
        throw error;
      }
      if (error?.name === "AbortError") {
        if (timedOut) {
          throw new ApiError("provider_timeout", "The request timed out.", undefined, 504);
        }
        throw new ApiError("request_aborted", "The request was cancelled.");
      }
      throw new ApiError(
        "backend_unreachable",
        "Cannot reach the FusionPDF backend at the configured address.",
        error instanceof Error ? error.message : String(error),
      );
    } finally {
      globalThis.clearTimeout(timeoutId);
      signal?.removeEventListener("abort", abortFromCaller);
    }
  }
}

export const api = new FusionPdfApi();

async function readResponsePayload(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      return await response.json();
    } catch {
      return null;
    }
  }

  const text = await response.text();
  return text ? { error: { code: DEFAULT_ERROR_CODE, message: text } } : null;
}

function createResponseError(status, payload) {
  const error = payload?.error;
  return new ApiError(
    error?.code || DEFAULT_ERROR_CODE,
    error?.message || `Request failed with status ${status}.`,
    error?.details,
    status,
  );
}

export function errorMessageFor(error) {
  const messages = {
    backend_unreachable: `Cannot reach the backend at ${api.baseUrl}.`,
    unsupported_file: "Only unencrypted PDF files are supported.",
    file_too_large: "This PDF exceeds the backend upload limit.",
    document_not_found: "The document session was not found. Open the PDF again.",
    document_expired: "The document session expired. Open the PDF again.",
    invalid_page: "The requested page is outside the document range.",
    block_not_found: "The selected text block is no longer available.",
    layout_model_unavailable: "The server-side layout model is not ready.",
    layout_failed: "Text layout failed for this page.",
    provider_not_configured: "Configure a translation API to continue.",
    provider_timeout: "The translation model timed out. Try again.",
    provider_output_truncated:
      "The translation exceeded the model token limit. Open Advanced Settings, turn off reasoning, or lower Thinking effort and retry.",
    provider_empty_content:
      "The model returned no translatable content. Try again.",
    provider_invalid_response:
      "The model returned an invalid response. Check model compatibility.",
    provider_request_failed: "The translation model rejected the request.",
    request_aborted: "The request was cancelled.",
    internal_error: "The backend returned an unexpected error.",
  };

  return messages[error?.code] || error?.message || "Unexpected frontend error.";
}

export function isDocumentSessionError(error) {
  return error?.code === "document_not_found" || error?.code === "document_expired";
}
