import assert from "node:assert/strict";
import test from "node:test";

import {
  ApiError,
  FusionPdfApi,
  errorMessageFor,
  isDocumentSessionError,
} from "../api.js";
import { createSingleFlight } from "../single-flight.js";
import { createProviderStorage } from "../provider-storage.js";

function jsonResponse(status, payload) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("uploadDocument sends multipart data and returns metadata", async () => {
  let requestUrl;
  let requestOptions;
  const apiClient = new FusionPdfApi({
    baseUrl: "http://127.0.0.1:8000/api/v1",
    fetchImpl: async (url, options) => {
      requestUrl = url;
      requestOptions = options;
      return jsonResponse(201, {
        document_id: "00000000-0000-4000-8000-000000000001",
        filename: "paper.pdf",
        page_count: 12,
        size_bytes: 42,
        created_at: "2026-09-12T00:00:00Z",
        expires_at: "2026-09-12T00:30:00Z",
      });
    },
  });

  const result = await apiClient.uploadDocument(
    new Blob(["%PDF-1.7"], { type: "application/pdf" }),
  );

  assert.equal(requestUrl, "http://127.0.0.1:8000/api/v1/documents");
  assert.equal(requestOptions.method, "POST");
  assert.ok(requestOptions.body instanceof FormData);
  assert.equal(result.page_count, 12);
});

test("maps contract errors without losing details", async () => {
  const apiClient = new FusionPdfApi({
    fetchImpl: async () =>
      jsonResponse(422, {
        error: {
          code: "invalid_page",
          message: "Page outside range.",
          details: { pages: [4], page_count: 2 },
        },
      }),
  });

  await assert.rejects(
    apiClient.locateTextBlocks("document-id", [4]),
    (error) => {
      assert.ok(error instanceof ApiError);
      assert.equal(error.code, "invalid_page");
      assert.equal(error.status, 422);
      assert.deepEqual(error.details, { pages: [4], page_count: 2 });
      return true;
    },
  );
});

test("maps provider timeout and unconfigured messages", () => {
  assert.equal(
    errorMessageFor(new ApiError("provider_timeout")),
    "The translation model timed out. Try again.",
  );
  assert.equal(
    errorMessageFor(new ApiError("provider_not_configured")),
    "Configure a translation API to continue.",
  );
  assert.equal(
    errorMessageFor(new ApiError("provider_output_truncated")),
    "The translation exceeded the model token limit. Open Advanced Settings, turn off reasoning, or lower Thinking effort and retry.",
  );
  assert.equal(
    errorMessageFor(new ApiError("provider_empty_content")),
    "The model returned no translatable content. Try again.",
  );
  assert.equal(
    errorMessageFor(new ApiError("provider_invalid_response")),
    "The model returned an invalid response. Check model compatibility.",
  );
});

test("maps provider timeout responses from the contract", async () => {
  const apiClient = new FusionPdfApi({
    fetchImpl: async () =>
      jsonResponse(504, {
        error: { code: "provider_timeout", message: "Provider timed out." },
      }),
  });

  await assert.rejects(
    apiClient.testProvider({}),
    (error) => error instanceof ApiError && error.code === "provider_timeout",
  );
});

test("maps file validation errors to user-facing recovery text", () => {
  assert.equal(
    errorMessageFor(new ApiError("unsupported_file")),
    "Only unencrypted PDF files are supported.",
  );
  assert.equal(
    errorMessageFor(new ApiError("file_too_large")),
    "This PDF exceeds the backend upload limit.",
  );
});

test("maps network failures to backend_unreachable", async () => {
  const apiClient = new FusionPdfApi({
    fetchImpl: async () => {
      throw new TypeError("fetch failed");
    },
  });

  await assert.rejects(
    apiClient.getHealth(),
    (error) => error instanceof ApiError && error.code === "backend_unreachable",
  );
});

test("document session errors are identified for recovery", async () => {
  const apiClient = new FusionPdfApi({
    fetchImpl: async () =>
      jsonResponse(410, {
        error: { code: "document_expired", message: "Expired." },
      }),
  });

  await assert.rejects(
    apiClient.locateTextBlocks("document-id", [1]),
    (error) => error.code === "document_expired" && isDocumentSessionError(error),
  );
});

test("single-flight prevents duplicate translation work for one interaction", async () => {
  const requests = createSingleFlight();
  let requestCount = 0;
  const task = async () => {
    requestCount += 1;
    await new Promise((resolve) => setTimeout(resolve, 20));
    return "translated";
  };

  const pointerOver = requests.run("document:block:Simplified Chinese", task);
  const focusIn = requests.run("document:block:Simplified Chinese", task);
  const [first, second] = await Promise.all([pointerOver, focusIn]);

  assert.equal(requestCount, 1);
  assert.equal(first, "translated");
  assert.equal(second, "translated");
});

test("provider storage keeps API keys out of localStorage", async () => {
  const localData = new Map();
  const extensionData = new Map();
  const localStorage = {
    getItem: (key) => localData.get(key) ?? null,
    setItem: (key, value) => localData.set(key, value),
  };
  const chromeStorage = {
    get: async (key) => ({ [key]: extensionData.get(key) }),
    set: async (value) => {
      for (const [key, item] of Object.entries(value)) {
        extensionData.set(key, item);
      }
    },
    remove: async (key) => extensionData.delete(key),
  };
  const storage = createProviderStorage({ localStorage, chromeStorage });

  await storage.save({
    baseUrl: "https://example.com/v1",
    model: "vision-model",
    rememberApiKey: true,
    apiKey: "secret-key",
  });

  assert.equal(extensionData.get("fusionpdf.apiKey"), "secret-key");
  assert.equal(
    JSON.parse(localData.get("fusionpdf.providerSettings")).apiKey,
    undefined,
  );

  const restored = await storage.load();
  assert.equal(restored.apiKey, "secret-key");
  assert.equal(restored.baseUrl, "https://example.com/v1");
  assert.equal(restored.model, "vision-model");

  await storage.save({
    baseUrl: "https://example.com/v1",
    model: "vision-model",
    rememberApiKey: false,
    apiKey: "secret-key",
  });
  assert.equal(extensionData.has("fusionpdf.apiKey"), false);
});
