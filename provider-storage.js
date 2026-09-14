const PROVIDER_SETTINGS_KEY = "fusionpdf.providerSettings";
const API_KEY_STORAGE_KEY = "fusionpdf.apiKey";

export function createProviderStorage({
  localStorage = globalThis.localStorage,
  chromeStorage = globalThis.chrome?.storage?.local,
} = {}) {
  const extensionStorageAvailable = Boolean(
    chromeStorage?.get && chromeStorage?.set && chromeStorage?.remove,
  );

  return {
    get extensionStorageAvailable() {
      return extensionStorageAvailable;
    },

    async load() {
      const settings = readJson(localStorage, PROVIDER_SETTINGS_KEY) || {};
      const result = {
        baseUrl: typeof settings.baseUrl === "string" ? settings.baseUrl : "",
        model: typeof settings.model === "string" ? settings.model : "",
        rememberApiKey: settings.rememberApiKey === true,
        apiKey: "",
      };

      if (result.rememberApiKey && extensionStorageAvailable) {
        try {
          const stored = await chromeStorage.get(API_KEY_STORAGE_KEY);
          result.apiKey = typeof stored?.[API_KEY_STORAGE_KEY] === "string"
            ? stored[API_KEY_STORAGE_KEY]
            : "";
        } catch {
          result.apiKey = "";
        }
      }

      return result;
    },

    async save({ baseUrl, model, rememberApiKey, apiKey }) {
      writeJson(localStorage, PROVIDER_SETTINGS_KEY, {
        baseUrl,
        model,
        rememberApiKey: Boolean(rememberApiKey),
      });

      if (!extensionStorageAvailable) {
        return;
      }

      try {
        if (rememberApiKey && apiKey) {
          await chromeStorage.set({ [API_KEY_STORAGE_KEY]: apiKey });
        } else {
          await chromeStorage.remove(API_KEY_STORAGE_KEY);
        }
      } catch {
        // A storage failure must not block the translation workflow.
      }
    },
  };
}

function readJson(storage, key) {
  try {
    const value = storage?.getItem(key);
    return value ? JSON.parse(value) : null;
  } catch {
    return null;
  }
}

function writeJson(storage, key, value) {
  try {
    storage?.setItem(key, JSON.stringify(value));
  } catch {
    // Storage may be unavailable for some file URLs.
  }
}
