import assert from "node:assert/strict";
import test from "node:test";

import { FusionPdfApi } from "../api.js";
import {
  buildProviderCacheSignature,
  buildProviderRequestConfig,
} from "../provider-request.js";
import { createSingleFlight } from "../single-flight.js";

const baseInput = {
  baseUrl: "https://provider.example/v1",
  apiKey: "test-key",
  model: "deepseek-reasoner",
};

const reasoningCapabilities = {
  supportsReasoning: true,
  supportsReasoningEffort: true,
  reasoningEffortValues: ["low", "high", "max"],
};

function providerFor({
  reasoningEnabled,
  thinkingEffort,
  capabilities = reasoningCapabilities,
}) {
  return buildProviderRequestConfig({
    ...baseInput,
    capabilities,
    advancedSettings: { reasoningEnabled, thinkingEffort },
  });
}

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("DeepSeek-disabled-low request includes reasoning disabled and low effort", () => {
  assert.deepEqual(
    providerFor({ reasoningEnabled: false, thinkingEffort: "low" }),
    {
      base_url: baseInput.baseUrl,
      api_key: baseInput.apiKey,
      model: baseInput.model,
      reasoning_enabled: false,
      reasoning_effort: "low",
    },
  );
});

test("DeepSeek-enabled request includes enabled state and selected effort", () => {
  assert.equal(
    providerFor({ reasoningEnabled: true, thinkingEffort: "low" }).reasoning_enabled,
    true,
  );
  assert.equal(
    providerFor({ reasoningEnabled: true, thinkingEffort: "high" }).reasoning_effort,
    "high",
  );
  assert.equal(
    providerFor({ reasoningEnabled: true, thinkingEffort: "max" }).reasoning_effort,
    "max",
  );
});

test("unsupported providers omit reasoning fields", () => {
  const provider = providerFor({
    reasoningEnabled: true,
    thinkingEffort: "max",
    capabilities: {
      supportsReasoning: false,
      supportsReasoningEffort: false,
      reasoningEffortValues: ["low"],
    },
  });

  assert.equal("reasoning_enabled" in provider, false);
  assert.equal("reasoning_effort" in provider, false);
});

test("Provider Test and Translation send the same provider payload", async () => {
  const provider = providerFor({ reasoningEnabled: true, thinkingEffort: "high" });
  const requestBodies = [];
  const apiClient = new FusionPdfApi({
    fetchImpl: async (url, options) => {
      requestBodies.push(JSON.parse(options.body));
      if (url.endsWith("/providers/test")) {
        return jsonResponse({
          ok: true,
          model: "deepseek-reasoner",
          message: "OK",
          supports_reasoning: true,
          supports_reasoning_effort: true,
          reasoning_effort_values: ["low", "high", "max"],
        });
      }
      return jsonResponse({
        document_id: "document-id",
        target_language: "Simplified Chinese",
        translations: [{ block_id: "block-id", text: "translated" }],
      });
    },
  });

  await apiClient.translateTextBlocks("document-id", {
    blockIds: ["block-id"],
    targetLanguage: "Simplified Chinese",
    provider,
  });
  await apiClient.testProvider(provider);

  assert.deepEqual(requestBodies[0].provider, provider);
  assert.deepEqual(requestBodies[1].provider, provider);
});

test("cache signatures isolate reasoning state and effort", () => {
  const disabledLow = providerFor({ reasoningEnabled: false, thinkingEffort: "low" });
  const enabledLow = providerFor({ reasoningEnabled: true, thinkingEffort: "low" });
  const enabledHigh = providerFor({ reasoningEnabled: true, thinkingEffort: "high" });
  const unsupported = providerFor({
    reasoningEnabled: true,
    thinkingEffort: "high",
    capabilities: {
      supportsReasoning: false,
      supportsReasoningEffort: false,
      reasoningEffortValues: ["low"],
    },
  });

  assert.notEqual(
    buildProviderCacheSignature(disabledLow),
    buildProviderCacheSignature(enabledLow),
  );
  assert.notEqual(
    buildProviderCacheSignature(enabledLow),
    buildProviderCacheSignature(enabledHigh),
  );
  assert.match(buildProviderCacheSignature(unsupported), /reasoning-unsupported/);
  assert.match(buildProviderCacheSignature(unsupported), /effort-unsupported/);
});

test("same provider configuration performs one POST under single-flight", async () => {
  const provider = providerFor({ reasoningEnabled: true, thinkingEffort: "low" });
  const signature = buildProviderCacheSignature(provider);
  const singleFlight = createSingleFlight();
  let posts = 0;
  const apiClient = new FusionPdfApi({
    fetchImpl: async () => {
      posts += 1;
      await new Promise((resolve) => setTimeout(resolve, 15));
      return jsonResponse({
        document_id: "document-id",
        target_language: "Simplified Chinese",
        translations: [{ block_id: "block-id", text: "translated" }],
      });
    },
  });

  const send = () =>
    singleFlight.run(signature, () =>
      apiClient.translateTextBlocks("document-id", {
        blockIds: ["block-id"],
        targetLanguage: "Simplified Chinese",
        provider,
      }),
    );

  await Promise.all([send(), send()]);
  assert.equal(posts, 1);
});
