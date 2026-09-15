export const DEFAULT_TRANSLATION_FONT_SIZE = 12;
export const TRANSLATION_FONT_SIZES = [12, 14, 16, 18];
export const THINKING_EFFORT_VALUES = ["low", "high", "max"];
export const DEFAULT_ADVANCED_SETTINGS = Object.freeze({
  reasoningEnabled: false,
  thinkingEffort: "low",
  reasoningTouched: false,
});

const TRANSLATION_FONT_SIZE_KEY = "fusionpdf.translationFontSize";
const ADVANCED_SETTINGS_KEY = "fusionpdf.advancedSettings";
const MODEL_CAPABILITY_SUMMARY_KEY = "fusionpdf.modelCapabilitySummary";

export function createPreferenceStorage({
  chromeStorage = globalThis.chrome?.storage?.local,
} = {}) {
  const extensionStorageAvailable = Boolean(
    chromeStorage?.get && chromeStorage?.set,
  );

  return {
    get extensionStorageAvailable() {
      return extensionStorageAvailable;
    },

    async loadTranslationFontSize() {
      if (!extensionStorageAvailable) {
        return DEFAULT_TRANSLATION_FONT_SIZE;
      }

      try {
        const stored = await chromeStorage.get(TRANSLATION_FONT_SIZE_KEY);
        return normalizeTranslationFontSize(stored?.[TRANSLATION_FONT_SIZE_KEY]);
      } catch {
        return DEFAULT_TRANSLATION_FONT_SIZE;
      }
    },

    async saveTranslationFontSize(value) {
      if (!extensionStorageAvailable) {
        return;
      }

      try {
        await chromeStorage.set({
          [TRANSLATION_FONT_SIZE_KEY]: normalizeTranslationFontSize(value),
        });
      } catch {
        // Preference persistence must not block the reader.
      }
    },

    async loadAdvancedSettings() {
      if (!extensionStorageAvailable) {
        return { ...DEFAULT_ADVANCED_SETTINGS };
      }

      try {
        const stored = await chromeStorage.get(ADVANCED_SETTINGS_KEY);
        return normalizeAdvancedSettings(stored?.[ADVANCED_SETTINGS_KEY]);
      } catch {
        return { ...DEFAULT_ADVANCED_SETTINGS };
      }
    },

    async saveAdvancedSettings(settings) {
      if (!extensionStorageAvailable) {
        return;
      }

      try {
        await chromeStorage.set({
          [ADVANCED_SETTINGS_KEY]: normalizeAdvancedSettings(settings),
        });
      } catch {
        // Preference persistence must not block the reader.
      }
    },

    async loadModelCapabilitySummary({ baseUrl, model }) {
      if (!extensionStorageAvailable) {
        return null;
      }

      try {
        const stored = await chromeStorage.get(MODEL_CAPABILITY_SUMMARY_KEY);
        return normalizeModelCapabilitySummary(
          stored?.[MODEL_CAPABILITY_SUMMARY_KEY],
          { baseUrl, model },
        );
      } catch {
        return null;
      }
    },

    async saveModelCapabilitySummary({ baseUrl, model, capabilities }) {
      if (!extensionStorageAvailable) {
        return;
      }

      const summary =
        baseUrl && model
          ? {
              baseUrl,
              model,
              supportsReasoning: capabilities.supportsReasoning === true,
              supportsReasoningEffort: capabilities.supportsReasoningEffort === true,
              reasoningEffortValues: capabilities.reasoningEffortValues,
            }
          : null;

      try {
        await chromeStorage.set({
          [MODEL_CAPABILITY_SUMMARY_KEY]: summary,
        });
      } catch {
        // Capability caching must not block the reader.
      }
    },

    async clearModelCapabilitySummary() {
      if (!extensionStorageAvailable) {
        return;
      }

      try {
        await chromeStorage.set({
          [MODEL_CAPABILITY_SUMMARY_KEY]: null,
        });
      } catch {
        // Capability caching must not block the reader.
      }
    },
  };
}

export function normalizeTranslationFontSize(value) {
  const numericValue = Number(value);
  return TRANSLATION_FONT_SIZES.includes(numericValue)
    ? numericValue
    : DEFAULT_TRANSLATION_FONT_SIZE;
}

export function translationLineHeightFor(fontSize) {
  return normalizeTranslationFontSize(fontSize) + 6;
}

export function normalizeAdvancedSettings(settings = {}) {
  return {
    reasoningEnabled: settings.reasoningEnabled === true,
    thinkingEffort: THINKING_EFFORT_VALUES.includes(settings.thinkingEffort)
      ? settings.thinkingEffort
      : DEFAULT_ADVANCED_SETTINGS.thinkingEffort,
    reasoningTouched: settings.reasoningTouched === true,
  };
}

export function normalizeModelCapabilitySummary(summary, { baseUrl, model } = {}) {
  if (
    !summary ||
    summary.baseUrl !== baseUrl ||
    summary.model !== model
  ) {
    return null;
  }

  const supportsReasoning = summary.supportsReasoning === true;
  const supportsReasoningEffort =
    supportsReasoning && summary.supportsReasoningEffort === true;
  const reasoningEffortValues = Array.isArray(summary.reasoningEffortValues)
    ? summary.reasoningEffortValues.filter((value) =>
        THINKING_EFFORT_VALUES.includes(value),
      )
    : [];

  return {
    supportsReasoning,
    supportsReasoningEffort,
    reasoningEffortValues:
      supportsReasoningEffort && reasoningEffortValues.length
        ? reasoningEffortValues
        : ["low"],
  };
}
