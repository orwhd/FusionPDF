const DEFAULT_API_V2_BASE = "http://127.0.0.1:18100/api/v2";
const DEFAULT_API_V1_BASE = "http://127.0.0.1:18100/api/v1";
const OPEN_READER_MENU_ID = "open-fusionpdf";
const TOGGLE_WEB_MENU_ID = "toggle-web-translation";
const TOGGLE_HOTZONES_MENU_ID = "toggle-web-hotzones";

const STORAGE_DEFAULTS = {
  "fusionpdf.webEnabled": true,
  "fusionpdf.webShowHotzones": true,
  "fusionpdf.selectedLanguage": "Simplified Chinese",
  "fusionpdf.translationFontSize": 12,
};

async function openReaderTab() {
  const readerUrl = chrome.runtime.getURL("reader.html");
  await chrome.tabs.create({ url: readerUrl });
}

async function resolveApiV2Base() {
  try {
    const stored = await chrome.storage.local.get("fusionpdf.webApiBaseUrl");
    const custom = String(stored?.["fusionpdf.webApiBaseUrl"] || "").trim();
    if (custom) {
      return custom.replace(/\/+$/, "");
    }
  } catch {
    // Fall back to default local backend.
  }
  return DEFAULT_API_V2_BASE;
}

async function resolveApiV1Base() {
  const v2 = await resolveApiV2Base();
  if (v2.endsWith("/api/v2")) {
    return `${v2.slice(0, -7)}/api/v1`;
  }
  return DEFAULT_API_V1_BASE;
}

async function checkBackendHealth() {
  const v1Base = await resolveApiV1Base();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 3500);
  try {
    const response = await fetch(`${v1Base}/health`, {
      method: "GET",
      signal: controller.signal,
    });
    if (!response.ok) {
      return { ok: false, status: response.status, baseUrl: v1Base };
    }
    const payload = await response.json();
    return {
      ok: payload?.status === "ok",
      translationConfigured: Boolean(payload?.translation_configured),
      version: payload?.version || "",
      baseUrl: v1Base,
    };
  } catch {
    return { ok: false, status: 0, baseUrl: v1Base };
  } finally {
    clearTimeout(timeoutId);
  }
}

async function updateActionBadge(enabled) {
  try {
    await chrome.action.setBadgeText({ text: enabled ? "ON" : "" });
    if (enabled) {
      await chrome.action.setBadgeBackgroundColor({ color: "#2563eb" });
    }
  } catch {
    // Badge updates are best-effort.
  }
}

async function ensureContextMenus({ webEnabled = true, showHotzones = true } = {}) {
  await new Promise((resolve) => {
    chrome.contextMenus.removeAll(() => {
      chrome.contextMenus.create({
        id: TOGGLE_HOTZONES_MENU_ID,
        type: "checkbox",
        checked: Boolean(showHotzones),
        title: "显示 50% 蓝色热区",
        contexts: ["action", "page"],
      });
      chrome.contextMenus.create({
        id: TOGGLE_WEB_MENU_ID,
        type: "checkbox",
        checked: Boolean(webEnabled),
        title: "网页悬浮翻译",
        contexts: ["action", "page"],
      });
      chrome.contextMenus.create({
        id: OPEN_READER_MENU_ID,
        title: "打开 FusionPDF 阅读器",
        contexts: ["action", "page"],
      });
      resolve();
    });
  });
}

async function syncMenuCheckbox(menuId, checked) {
  try {
    await new Promise((resolve) => {
      chrome.contextMenus.update(menuId, { checked: Boolean(checked) }, () => {
        void chrome.runtime.lastError;
        resolve();
      });
    });
  } catch {
    // Ignore when menu is not yet initialized.
  }
}

async function notifyTabToast(tabId, text) {
  if (tabId === undefined) {
    return;
  }
  try {
    await chrome.tabs.sendMessage(tabId, {
      type: "FUSIONPDF_TOAST",
      text,
    });
  } catch {
    // Tab may not accept content scripts (e.g., chrome:// pages).
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  try {
    const existing = await chrome.storage.local.get(Object.keys(STORAGE_DEFAULTS));
    const toWrite = {};
    for (const [key, value] of Object.entries(STORAGE_DEFAULTS)) {
      if (existing[key] === undefined) {
        toWrite[key] = value;
      }
    }
    if (Object.keys(toWrite).length > 0) {
      await chrome.storage.local.set(toWrite);
    }
    const enabled =
      existing["fusionpdf.webEnabled"] !== undefined
        ? Boolean(existing["fusionpdf.webEnabled"])
        : STORAGE_DEFAULTS["fusionpdf.webEnabled"];
    const showHotzones =
      existing["fusionpdf.webShowHotzones"] !== undefined
        ? Boolean(existing["fusionpdf.webShowHotzones"])
        : STORAGE_DEFAULTS["fusionpdf.webShowHotzones"];
    await updateActionBadge(enabled);
    await ensureContextMenus({ webEnabled: enabled, showHotzones });
  } catch (err) {
    console.error("FusionPDF install setup failed:", err);
  }
});

chrome.runtime.onStartup.addListener(async () => {
  try {
    const stored = await chrome.storage.local.get([
      "fusionpdf.webEnabled",
      "fusionpdf.webShowHotzones",
    ]);
    const enabled =
      stored["fusionpdf.webEnabled"] !== undefined
        ? Boolean(stored["fusionpdf.webEnabled"])
        : STORAGE_DEFAULTS["fusionpdf.webEnabled"];
    const showHotzones =
      stored["fusionpdf.webShowHotzones"] !== undefined
        ? Boolean(stored["fusionpdf.webShowHotzones"])
        : STORAGE_DEFAULTS["fusionpdf.webShowHotzones"];
    await updateActionBadge(enabled);
    await ensureContextMenus({ webEnabled: enabled, showHotzones });
  } catch (err) {
    console.error("FusionPDF startup sync failed:", err);
  }
});

chrome.storage.onChanged.addListener(async (changes, areaName) => {
  if (areaName !== "local") {
    return;
  }
  if ("fusionpdf.webEnabled" in changes) {
    const enabled = Boolean(changes["fusionpdf.webEnabled"].newValue);
    await updateActionBadge(enabled);
    await syncMenuCheckbox(TOGGLE_WEB_MENU_ID, enabled);
  }
  if ("fusionpdf.webShowHotzones" in changes) {
    const showHotzones = Boolean(changes["fusionpdf.webShowHotzones"].newValue);
    await syncMenuCheckbox(TOGGLE_HOTZONES_MENU_ID, showHotzones);
  }
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  try {
    if (info.menuItemId === OPEN_READER_MENU_ID) {
      await openReaderTab();
      return;
    }
    if (info.menuItemId === TOGGLE_HOTZONES_MENU_ID) {
      const stored = await chrome.storage.local.get("fusionpdf.webShowHotzones");
      const current =
        stored["fusionpdf.webShowHotzones"] !== undefined
          ? Boolean(stored["fusionpdf.webShowHotzones"])
          : true;
      const next =
        typeof info.checked === "boolean" ? info.checked : !current;
      await chrome.storage.local.set({ "fusionpdf.webShowHotzones": next });
      await syncMenuCheckbox(TOGGLE_HOTZONES_MENU_ID, next);
      await notifyTabToast(
        tab?.id,
        next ? "FusionPDF 蓝色热区已显示" : "FusionPDF 蓝色热区已隐藏",
      );
      return;
    }
    if (info.menuItemId === TOGGLE_WEB_MENU_ID) {
      const stored = await chrome.storage.local.get("fusionpdf.webEnabled");
      const current =
        stored["fusionpdf.webEnabled"] !== undefined
          ? Boolean(stored["fusionpdf.webEnabled"])
          : true;
      const next =
        typeof info.checked === "boolean" ? info.checked : !current;
      await chrome.storage.local.set({ "fusionpdf.webEnabled": next });
      await updateActionBadge(next);
      await syncMenuCheckbox(TOGGLE_WEB_MENU_ID, next);
      await notifyTabToast(
        tab?.id,
        next ? "FusionPDF 网页悬浮翻译已开启" : "FusionPDF 网页悬浮翻译已关闭",
      );
    }
  } catch (err) {
    console.error("FusionPDF context menu action failed:", err);
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type === "FUSIONPDF_HEALTH") {
    (async () => {
      const health = await checkBackendHealth();
      sendResponse(health);
    })();
    return true;
  }

  if (message?.type === "FUSIONPDF_OPEN_READER") {
    (async () => {
      await openReaderTab();
      sendResponse({ ok: true });
    })();
    return true;
  }

  return false;
});

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "fusionpdf-web-translate") {
    return;
  }

  const controllers = new Map();

  port.onDisconnect.addListener(() => {
    for (const controller of controllers.values()) {
      controller.abort();
    }
    controllers.clear();
  });

  port.onMessage.addListener(async (msg) => {
    if (!msg?.type || !msg.requestId) {
      return;
    }

    if (msg.type === "ABORT") {
      const existing = controllers.get(msg.requestId);
      if (existing) {
        existing.abort();
        controllers.delete(msg.requestId);
      }
      return;
    }

    if (msg.type !== "TRANSLATE") {
      return;
    }

    const requestId = msg.requestId;
    const controller = new AbortController();
    controllers.set(requestId, controller);
    let timedOut = false;
    const timeoutId = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, 20000);

    try {
      const v2Base = await resolveApiV2Base();
      const response = await fetch(`${v2Base}/web/translations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(msg.payload),
        signal: controller.signal,
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        port.postMessage({
          requestId,
          ok: false,
          code: data?.error?.code || "internal_error",
          message:
            data?.error?.message || `Translation failed (HTTP ${response.status}).`,
        });
        return;
      }
      port.postMessage({
        requestId,
        ok: true,
        text: data?.text || "",
      });
    } catch (err) {
      if (timedOut) {
        try {
          port.postMessage({
            requestId,
            ok: false,
            code: "provider_timeout",
            message: "Local translation backend timed out.",
          });
        } catch {
          // Port already disconnected.
        }
        return;
      }
      if (controller.signal.aborted || err?.name === "AbortError") {
        try {
          port.postMessage({
            requestId,
            ok: false,
            code: "request_aborted",
            message: "The request was cancelled.",
          });
        } catch {
          // Port already disconnected.
        }
        return;
      }
      try {
        port.postMessage({
          requestId,
          ok: false,
          code: "backend_unreachable",
          message: "Cannot reach local FusionPDF backend at 127.0.0.1:18100.",
        });
      } catch {
        // Port already disconnected.
      }
    } finally {
      clearTimeout(timeoutId);
      controllers.delete(requestId);
    }
  });
});
