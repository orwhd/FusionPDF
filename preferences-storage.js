export const DEFAULT_TRANSLATION_FONT_SIZE = 12;
export const TRANSLATION_FONT_SIZES = [12, 14, 16, 18];

const TRANSLATION_FONT_SIZE_KEY = "fusionpdf.translationFontSize";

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
