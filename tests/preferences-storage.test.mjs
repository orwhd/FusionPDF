import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_ADVANCED_SETTINGS,
  DEFAULT_TRANSLATION_FONT_SIZE,
  createPreferenceStorage,
  normalizeAdvancedSettings,
  normalizeModelCapabilitySummary,
  normalizeTranslationFontSize,
  translationLineHeightFor,
} from "../preferences-storage.js";

test("translation font sizes default to 12px and support approved values", () => {
  assert.equal(DEFAULT_TRANSLATION_FONT_SIZE, 12);
  assert.equal(normalizeTranslationFontSize("16"), 16);
  assert.equal(normalizeTranslationFontSize(18), 18);
  assert.equal(normalizeTranslationFontSize(99), 12);
  assert.equal(translationLineHeightFor(12), 18);
  assert.equal(translationLineHeightFor(18), 24);
});

test("translation font size persists in extension storage", async () => {
  const storageData = new Map();
  const chromeStorage = {
    get: async (key) => ({ [key]: storageData.get(key) }),
    set: async (value) => {
      for (const [key, item] of Object.entries(value)) {
        storageData.set(key, item);
      }
    },
  };
  const storage = createPreferenceStorage({ chromeStorage });

  assert.equal(await storage.loadTranslationFontSize(), 12);
  await storage.saveTranslationFontSize(16);
  assert.equal(storageData.get("fusionpdf.translationFontSize"), 16);
  assert.equal(await storage.loadTranslationFontSize(), 16);
});

test("advanced settings persist in chrome storage with safe defaults", async () => {
  const storageData = new Map();
  const chromeStorage = {
    get: async (key) => ({ [key]: storageData.get(key) }),
    set: async (value) => {
      for (const [key, item] of Object.entries(value)) {
        storageData.set(key, item);
      }
    },
  };
  const storage = createPreferenceStorage({ chromeStorage });

  assert.deepEqual(await storage.loadAdvancedSettings(), DEFAULT_ADVANCED_SETTINGS);
  await storage.saveAdvancedSettings({
    reasoningEnabled: true,
    thinkingEffort: "high",
    reasoningTouched: true,
  });
  assert.deepEqual(await storage.loadAdvancedSettings(), {
    reasoningEnabled: true,
    thinkingEffort: "high",
    reasoningTouched: true,
  });
  assert.deepEqual(normalizeAdvancedSettings({ thinkingEffort: "invalid" }), {
    ...DEFAULT_ADVANCED_SETTINGS,
  });
});

test("model capability summaries are keyed by base URL and model", async () => {
  const storageData = new Map();
  const chromeStorage = {
    get: async (key) => ({ [key]: storageData.get(key) }),
    set: async (value) => {
      for (const [key, item] of Object.entries(value)) {
        storageData.set(key, item);
      }
    },
  };
  const storage = createPreferenceStorage({ chromeStorage });
  const capabilities = {
    supportsReasoning: true,
    supportsReasoningEffort: true,
    reasoningEffortValues: ["low", "max"],
  };

  await storage.saveModelCapabilitySummary({
    baseUrl: "https://provider-a.example/v1",
    model: "model-a",
    capabilities,
  });

  assert.deepEqual(
    await storage.loadModelCapabilitySummary({
      baseUrl: "https://provider-a.example/v1",
      model: "model-a",
    }),
    capabilities,
  );
  assert.equal(
    await storage.loadModelCapabilitySummary({
      baseUrl: "https://provider-b.example/v1",
      model: "model-a",
    }),
    null,
  );
  assert.equal(
    normalizeModelCapabilitySummary(
      {
        baseUrl: "https://provider-a.example/v1",
        model: "model-a",
        supportsReasoning: true,
        supportsReasoningEffort: false,
        reasoningEffortValues: ["low"],
        apiKey: "must-not-be-used",
      },
      {
        baseUrl: "https://provider-a.example/v1",
        model: "model-a",
      },
    ).apiKey,
    undefined,
  );

  await storage.clearModelCapabilitySummary();
  assert.equal(
    await storage.loadModelCapabilitySummary({
      baseUrl: "https://provider-a.example/v1",
      model: "model-a",
    }),
    null,
  );
});
