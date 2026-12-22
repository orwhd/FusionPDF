const STORAGE_KEYS = {
  enabled: "fusionpdf.webEnabled",
  showHotzones: "fusionpdf.webShowHotzones",
  imageOcr: "fusionpdf.webImageOcr",
  targetLanguage: "fusionpdf.selectedLanguage",
  fontSize: "fusionpdf.translationFontSize",
};

const webEnabledSwitch = document.querySelector("#webEnabledSwitch");
const showHotzonesSwitch = document.querySelector("#showHotzonesSwitch");
const imageOcrSwitch = document.querySelector("#imageOcrSwitch");
const targetLanguageSelect = document.querySelector("#targetLanguageSelect");
const fontSizeSelect = document.querySelector("#fontSizeSelect");
const backendStatus = document.querySelector("#backendStatus");
const openPdfReaderBtn = document.querySelector("#openPdfReaderBtn");

async function loadState() {
  try {
    const stored = await chrome.storage.local.get(Object.values(STORAGE_KEYS));
    webEnabledSwitch.checked =
      stored[STORAGE_KEYS.enabled] !== undefined
        ? Boolean(stored[STORAGE_KEYS.enabled])
        : true;
    showHotzonesSwitch.checked =
      stored[STORAGE_KEYS.showHotzones] !== undefined
        ? Boolean(stored[STORAGE_KEYS.showHotzones])
        : true;
    imageOcrSwitch.checked =
      stored[STORAGE_KEYS.imageOcr] !== undefined
        ? Boolean(stored[STORAGE_KEYS.imageOcr])
        : true;
    targetLanguageSelect.value =
      stored[STORAGE_KEYS.targetLanguage] || "Simplified Chinese";
    fontSizeSelect.value = String(stored[STORAGE_KEYS.fontSize] || 12);
  } catch {
    // Keep defaults if storage is unavailable.
  }
}

async function refreshHealth() {
  backendStatus.dataset.state = "checking";
  backendStatus.textContent = "检测中…";
  try {
    const health = await chrome.runtime.sendMessage({ type: "FUSIONPDF_HEALTH" });
    if (health?.ok) {
      backendStatus.dataset.state = "ok";
      backendStatus.textContent = "本地引擎在线";
    } else {
      backendStatus.dataset.state = "error";
      backendStatus.textContent = "后端未启动";
    }
  } catch {
    backendStatus.dataset.state = "error";
    backendStatus.textContent = "后端未启动";
  }
}

webEnabledSwitch.addEventListener("change", async () => {
  await chrome.storage.local.set({
    [STORAGE_KEYS.enabled]: webEnabledSwitch.checked,
  });
});

showHotzonesSwitch.addEventListener("change", async () => {
  await chrome.storage.local.set({
    [STORAGE_KEYS.showHotzones]: showHotzonesSwitch.checked,
  });
});

imageOcrSwitch.addEventListener("change", async () => {
  await chrome.storage.local.set({
    [STORAGE_KEYS.imageOcr]: imageOcrSwitch.checked,
  });
});

targetLanguageSelect.addEventListener("change", async () => {
  await chrome.storage.local.set({
    [STORAGE_KEYS.targetLanguage]: targetLanguageSelect.value,
  });
});

fontSizeSelect.addEventListener("change", async () => {
  await chrome.storage.local.set({
    [STORAGE_KEYS.fontSize]: Number(fontSizeSelect.value),
  });
});

openPdfReaderBtn.addEventListener("click", async () => {
  await chrome.runtime.sendMessage({ type: "FUSIONPDF_OPEN_READER" });
  window.close();
});

document.addEventListener("DOMContentLoaded", async () => {
  await loadState();
  await refreshHealth();
});
