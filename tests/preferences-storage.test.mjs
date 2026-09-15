import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_ADVANCED_SETTINGS,
  DEFAULT_TRANSLATION_FONT_SIZE,
  createPreferenceStorage,
  normalizeAdvancedSettings,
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
    reasoningHintSeen: true,
  });
  assert.deepEqual(await storage.loadAdvancedSettings(), {
    reasoningEnabled: true,
    thinkingEffort: "high",
    reasoningTouched: true,
    reasoningHintSeen: true,
  });
  assert.deepEqual(normalizeAdvancedSettings({ thinkingEffort: "invalid" }), {
    ...DEFAULT_ADVANCED_SETTINGS,
  });
});
