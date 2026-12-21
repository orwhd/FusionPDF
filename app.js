import { api, errorMessageFor, isDocumentSessionError } from "./api.js";
import {
  createReasoningSuggestionSession,
  DEFAULT_MODEL_CAPABILITIES,
  getReasoningControlState,
  normalizeModelCapabilities,
} from "./model-capabilities.js";
import { getPageMetrics, loadPdf, renderPage } from "./pdf-renderer.js";
import {
  DEFAULT_ADVANCED_SETTINGS,
  createPreferenceStorage,
  translationLineHeightFor,
} from "./preferences-storage.js";
import { createProviderStorage } from "./provider-storage.js";
import {
  buildProviderCacheSignature,
  buildProviderRequestConfig,
} from "./provider-request.js";
import { createSingleFlight } from "./single-flight.js";

const app = document.querySelector("#app");
const sidebar = document.querySelector("#sidebar");
const sidebarToggle = document.querySelector("#sidebarToggle");
const languageToggle = document.querySelector("#languageToggle");
const languageMenu = document.querySelector("#languageMenu");
const selectedLanguageLabel = document.querySelector("#selectedLanguageLabel");
const openPdfButton = document.querySelector("#openPdfButton");
const pdfInput = document.querySelector("#pdfInput");
const fileName = document.querySelector("#fileName");
const documentName = document.querySelector("#documentName");
const pageIndicator = document.querySelector("#pageIndicator");
const openExternalButton = document.querySelector("#openExternalButton");
const downloadButton = document.querySelector("#downloadButton");
const welcomeView = document.querySelector("#welcomeView");
const homeView = document.querySelector("#homeView");
const openingState = document.querySelector("#openingState");
const openingMessage = document.querySelector("#openingMessage");
const welcomeError = document.querySelector("#welcomeError");
const welcomeErrorTitle = document.querySelector("#welcomeErrorTitle");
const welcomeErrorMessage = document.querySelector("#welcomeErrorMessage");
const warningTooltip = document.querySelector("#warningTooltip");
const noticeTitle = document.querySelector("#noticeTitle");
const noticeMessage = document.querySelector("#noticeMessage");
const endpointInput = document.querySelector("#endpointInput");
const apiKeyInput = document.querySelector("#apiKeyInput");
const rememberApiKeySwitch = document.querySelector("#rememberApiKeySwitch");
const translationFontSizeSelect = document.querySelector("#translationFontSizeSelect");
const advancedSettingsToggle = document.querySelector("#advancedSettingsToggle");
const advancedSettingsPanel = document.querySelector("#advancedSettingsPanel");
const reasoningSwitch = document.querySelector("#reasoningSwitch");
const thinkingEffortSelect = document.querySelector("#thinkingEffortSelect");
const reasoningSuggestion = document.querySelector("#reasoningSuggestion");
const modelInput = document.querySelector("#modelInput");
const testButton = document.querySelector("#testButton");
const pointerTranslationLayer = document.querySelector("#pointerTranslationLayer");
const pointerLoadingIndicator = document.querySelector("#pointerLoadingIndicator");
const translationBubble = document.querySelector("#translationBubble");
const translationBubbleText = translationBubble.querySelector("p");
const pdfScroller = document.querySelector("#pdfScroller");
const pdfPages = document.querySelector(".pdf-pages");
const settingsForm = document.querySelector("#sidebarPanel");

const allowedPdfTypes = new Set(["application/pdf"]);
const DEMO_PAGE_COUNT = 70;
const PDF_PAGE_WIDTH = 596;
const PDF_PAGE_STEP = 788;
const MIN_PDF_ZOOM = 0.5;
const MAX_PDF_ZOOM = 2.5;

let currentFile = null;
let currentDocument = null;
let pdfDocument = null;
let uploadController = null;
let pageObserver = null;
let pageViews = new Map();
let selectedLanguage = null;
let pdfZoom = 1;
let testTimer;
let ocrTimer;
let hoverDwellTimer;
let hoverExitTimer;
let pointerPosition = { x: 0, y: 0 };
let activeOcrArea = null;
let activeHoverTrigger = null;
let activeLogicalTargetId = "";
let activeRequestKey = "";
let translationController = null;
let backendHealth = null;
const translationRequests = createSingleFlight();
const translationCache = new Map();
const providerStorage = createProviderStorage();
const preferenceStorage = createPreferenceStorage();
let advancedSettings = { ...DEFAULT_ADVANCED_SETTINGS };
let modelCapabilities = { ...DEFAULT_MODEL_CAPABILITIES };
let reasoningSuggestionTimer;
const reasoningSuggestionSession = createReasoningSuggestionSession();

function delay(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}

function setSidebarCollapsed(collapsed) {
  sidebar.classList.toggle("is-panel-closed", collapsed);
  settingsForm.inert = collapsed;
  settingsForm.setAttribute("aria-hidden", String(collapsed));
  sidebarToggle.setAttribute("aria-expanded", String(!collapsed));
}

function setLanguageMenuOpen(open) {
  if (open) {
    setSidebarCollapsed(true);
  }

  languageMenu.dataset.open = String(open);
  languageMenu.setAttribute("aria-hidden", String(!open));
  languageMenu.inert = !open;
  languageToggle.setAttribute("aria-expanded", String(open));

  if (open) {
    window.requestAnimationFrame(() => {
      const activeItem =
        languageMenu.querySelector("[aria-current='true']") ??
        languageMenu.querySelector(".language-item");
      activeItem?.focus();
    });
  }
}

function setSelectedLanguage(language, persist) {
  selectedLanguage = language;
  selectedLanguageLabel.textContent = language;
  languageToggle.setAttribute("aria-label", `Translation language: ${language}`);

  languageMenu.querySelectorAll(".language-item").forEach((item) => {
    item.toggleAttribute("aria-current", item.dataset.language === language);
  });

  if (persist) {
    try {
      window.localStorage.setItem("fusionpdf.language", language);
    } catch {
      // Local storage can be unavailable for some file URLs; the UI still updates.
    }
    try {
      void globalThis.chrome?.storage?.local?.set?.({
        "fusionpdf.selectedLanguage": language,
      });
    } catch {
      // Extension storage is unavailable outside Chrome extension pages.
    }
  }
}

function restoreSelectedLanguage() {
  try {
    const storedLanguage = window.localStorage.getItem("fusionpdf.language");
    const language =
      storedLanguage === "Chinese (Simplified)" ? "Simplified Chinese" : storedLanguage;

    if (language) {
      setSelectedLanguage(language, false);
      window.localStorage.setItem("fusionpdf.language", language);
    }
  } catch {
    // Keep the default label when storage is unavailable.
  }
}

function selectLanguage(button) {
  setSelectedLanguage(button.dataset.language, true);
  setLanguageMenuOpen(false);
  if (warningTooltip.dataset.code === "invalid_request") {
    clearNotice();
  }
  languageToggle.focus();
}

function showWelcomeError(title, message) {
  welcomeErrorTitle.textContent = title;
  welcomeErrorMessage.textContent = message;
  welcomeError.hidden = false;
}

function clearWelcomeError() {
  welcomeError.hidden = true;
  welcomeErrorTitle.textContent = "";
  welcomeErrorMessage.textContent = "";
}

function showNotice(title, message, code = "notice") {
  noticeTitle.textContent = title;
  noticeMessage.textContent = message;
  warningTooltip.dataset.code = code;
  warningTooltip.hidden = false;
}

function clearNotice() {
  warningTooltip.dataset.code = "";
  warningTooltip.hidden = true;
}

function setOpeningState(message) {
  if (!message) {
    openingState.hidden = true;
    openPdfButton.hidden = false;
    return;
  }

  openingMessage.textContent = message;
  openingState.hidden = false;
  openPdfButton.hidden = true;
}

function getPageCount() {
  return currentDocument?.page_count || DEMO_PAGE_COUNT;
}

function buildProviderOverride() {
  return buildProviderRequestConfig({
    baseUrl: endpointInput.value.trim(),
    apiKey: apiKeyInput.value.trim(),
    model: modelInput.value.trim(),
    capabilities: modelCapabilities,
    advancedSettings,
  });
}

function providerCacheSignature() {
  return buildProviderCacheSignature(buildProviderOverride());
}

async function persistProviderSettings() {
  await providerStorage.save({
    baseUrl: endpointInput.value.trim(),
    model: modelInput.value.trim(),
    rememberApiKey: rememberApiKeySwitch.getAttribute("aria-checked") === "true",
    apiKey: apiKeyInput.value.trim(),
  });
}

async function restoreProviderSettings() {
  const stored = await providerStorage.load();
  endpointInput.value = stored.baseUrl;
  modelInput.value = stored.model;
  rememberApiKeySwitch.disabled = !providerStorage.extensionStorageAvailable;

  if (stored.rememberApiKey) {
    rememberApiKeySwitch.setAttribute("aria-checked", "true");
    apiKeyInput.value = stored.apiKey;
  }
}

function applyTranslationFontSize(fontSize) {
  document.documentElement.style.setProperty(
    "--translation-bubble-font-size",
    `${fontSize}px`,
  );
  document.documentElement.style.setProperty(
    "--translation-bubble-line-height",
    `${translationLineHeightFor(fontSize)}px`,
  );
}

async function restoreTranslationFontSize() {
  const fontSize = await preferenceStorage.loadTranslationFontSize();
  translationFontSizeSelect.value = String(fontSize);
  applyTranslationFontSize(fontSize);
}

function setAdvancedSettingsOpen(open, { focusReasoning = false } = {}) {
  advancedSettingsPanel.hidden = !open;
  advancedSettingsToggle.setAttribute("aria-expanded", String(open));

  if (open && focusReasoning) {
    window.requestAnimationFrame(() => {
      reasoningSwitch.focus();
      reasoningSwitch.scrollIntoView({ block: "nearest" });
    });
  }
}

function refreshReasoningControls() {
  const controlState = getReasoningControlState(
    modelCapabilities,
    advancedSettings.reasoningEnabled,
  );

  reasoningSwitch.setAttribute("aria-checked", String(advancedSettings.reasoningEnabled));
  reasoningSwitch.setAttribute("aria-disabled", String(controlState.reasoningUnsupported));
  thinkingEffortSelect.setAttribute("aria-disabled", String(controlState.effortUnsupported));
  thinkingEffortSelect.disabled = controlState.effortDisabled;

  for (const option of thinkingEffortSelect.options) {
    option.disabled = !controlState.effortValues.includes(option.value);
  }

  if (!controlState.effortValues.includes(advancedSettings.thinkingEffort)) {
    advancedSettings.thinkingEffort = controlState.effortValues[0] || "low";
  }
  thinkingEffortSelect.value = advancedSettings.thinkingEffort;
}

async function persistAdvancedSettings() {
  await preferenceStorage.saveAdvancedSettings(advancedSettings);
}

async function restoreAdvancedSettings() {
  advancedSettings = await preferenceStorage.loadAdvancedSettings();
  thinkingEffortSelect.value = advancedSettings.thinkingEffort;
  refreshReasoningControls();
}

function resetModelCapabilities() {
  modelCapabilities = { ...DEFAULT_MODEL_CAPABILITIES };
  translationCache.clear();
  refreshReasoningControls();
}

async function invalidateModelCapabilities() {
  resetModelCapabilities();
  await preferenceStorage.clearModelCapabilitySummary();
}

async function restoreModelCapabilitySummary() {
  const baseUrl = endpointInput.value.trim();
  const model = modelInput.value.trim();
  const summary = await preferenceStorage.loadModelCapabilitySummary({ baseUrl, model });

  if (!summary) {
    resetModelCapabilities();
    return;
  }

  modelCapabilities = normalizeModelCapabilities({
    supports_reasoning: summary.supportsReasoning,
    supports_reasoning_effort: summary.supportsReasoningEffort,
    reasoning_effort_values: summary.reasoningEffortValues,
  });
  translationCache.clear();
  refreshReasoningControls();
  void maybeShowReasoningSuggestion();
}

async function initializePreferences() {
  await restoreProviderSettings();
  await restoreTranslationFontSize();
  await restoreAdvancedSettings();
  await restoreModelCapabilitySummary();
}

async function applyModelCapabilities(payload) {
  modelCapabilities = normalizeModelCapabilities(payload);
  translationCache.clear();
  refreshReasoningControls();
  await preferenceStorage.saveModelCapabilitySummary({
    baseUrl: endpointInput.value.trim(),
    model: modelInput.value.trim(),
    capabilities: modelCapabilities,
  });
  void maybeShowReasoningSuggestion();
}

function showReasoningUnsupportedNotice() {
  showNotice(
    "Reasoning unavailable",
    "当前模型不支持 reasoning/思考强度切换",
    "reasoning_unsupported",
  );
}

function hideReasoningSuggestion() {
  window.clearTimeout(reasoningSuggestionTimer);
  reasoningSuggestion.classList.remove("is-visible");
  reasoningSuggestion.hidden = true;
}

async function maybeShowReasoningSuggestion() {
  if (
    !reasoningSuggestionSession.shouldShow(
      modelCapabilities,
      advancedSettings,
    )
  ) {
    return;
  }

  reasoningSuggestionSession.markShown();
  reasoningSuggestion.hidden = false;
  window.requestAnimationFrame(() => reasoningSuggestion.classList.add("is-visible"));

  reasoningSuggestionTimer = window.setTimeout(() => {
    reasoningSuggestion.classList.remove("is-visible");
    reasoningSuggestionTimer = window.setTimeout(() => {
      reasoningSuggestion.hidden = true;
    }, 320);
  }, 10000);
}

function showHome() {
  if (!currentDocument) {
    return;
  }

  fileName.textContent = currentDocument.filename;
  documentName.title = currentDocument.filename;
  welcomeView.hidden = true;
  homeView.hidden = false;
  pageIndicator.hidden = false;
  openExternalButton.hidden = false;
  downloadButton.hidden = false;
  openingState.hidden = true;
  app.dataset.view = "home";
  setOcrState("");
  resetPdfZoom();
  updatePageIndicator();
  clearWelcomeError();
}

function showWelcome({ title, message } = {}) {
  app.dataset.view = "welcome";
  welcomeView.hidden = false;
  homeView.hidden = true;
  fileName.textContent = "";
  documentName.title = "No PDF open";
  pageIndicator.hidden = true;
  openExternalButton.hidden = true;
  downloadButton.hidden = true;
  setOpeningState("");
  setOcrState("");
  clearNotice();

  if (title && message) {
    showWelcomeError(title, message);
  }
}

function resetDocumentSession() {
  pageObserver?.disconnect();
  pageObserver = null;
  pageViews.clear();
  translationCache.clear();
  endOcrInteraction();

  if (pdfDocument) {
    void pdfDocument.destroy();
  }

  pdfDocument = null;
  currentDocument = null;
  currentFile = null;
}

function noticeTitleFor(error) {
  const titles = {
    provider_not_configured: "Translation API required",
    provider_timeout: "Translation timed out",
    provider_output_truncated: "Translation limit reached",
    provider_empty_content: "No translation returned",
    provider_invalid_response: "Invalid model response",
    provider_request_failed: "Translation failed",
    invalid_page: "Page unavailable",
    block_not_found: "Text block unavailable",
    layout_model_unavailable: "Layout model unavailable",
    layout_failed: "Layout failed",
    backend_unreachable: "Backend unavailable",
    internal_error: "Unexpected error",
  };
  return titles[error?.code] || "Warning";
}

function handleApiError(error, { context = "general" } = {}) {
  if (error?.code === "request_aborted") {
    return;
  }

  const message = errorMessageFor(error);

  if (isDocumentSessionError(error)) {
    resetDocumentSession();
    showWelcome({
      title: "Document expired",
      message: "The server session expired. Open the PDF again to continue.",
    });
    return;
  }

  if (context === "upload") {
    setOpeningState("");
    showWelcomeError("Could not open PDF", message);
    return;
  }

  showNotice(noticeTitleFor(error), message, error?.code || "notice");

  if (error?.code === "provider_not_configured") {
    setSidebarCollapsed(false);
    apiKeyInput.focus();
  }
}

async function refreshHealth() {
  if (!currentDocument?.document_id) {
    return;
  }

  try {
    backendHealth = await api.getHealth();
    const providerOverride = buildProviderOverride();
    if (!backendHealth.translation_configured && !providerOverride) {
      showNotice(
        "Warning",
        "Configure a translation API to continue.",
        "provider_not_configured",
      );
    } else {
      clearNotice();
    }
  } catch (error) {
    handleApiError(error);
  }
}

function createPageView(pageNumber, metrics) {
  const pageElement = document.createElement("article");
  pageElement.className = "pdf-page is-document-page";
  pageElement.dataset.pageNumber = String(pageNumber);
  pageElement.style.aspectRatio = `${metrics.width} / ${metrics.height}`;
  pageElement.setAttribute("aria-label", `PDF page ${pageNumber}`);

  const canvasLayer = document.createElement("div");
  canvasLayer.className = "pdf-canvas-layer";

  const blockLayer = document.createElement("div");
  blockLayer.className = "pdf-block-layer";

  const statusElement = document.createElement("div");
  statusElement.className = "page-layout-status";
  statusElement.hidden = true;
  const statusText = document.createElement("span");
  const retryButton = document.createElement("button");
  retryButton.type = "button";
  retryButton.textContent = "Retry";
  retryButton.hidden = true;
  statusElement.append(statusText, retryButton);
  pageElement.append(canvasLayer, blockLayer, statusElement);

  const view = {
    pageNumber,
    element: pageElement,
    canvasLayer,
    blockLayer,
    statusElement,
    statusText,
    retryButton,
    pdfWidth: metrics.width,
    pdfHeight: metrics.height,
    rendered: false,
    renderPromise: null,
    layoutState: "idle",
    layoutPromise: null,
    blocks: [],
  };

  retryButton.addEventListener("click", () => {
    view.layoutState = "idle";
    view.layoutPromise = null;
    view.statusElement.hidden = true;
    void ensurePageLayout(view);
  });

  return view;
}

async function ensurePageRendered(view) {
  if (view.rendered) {
    return;
  }

  if (view.renderPromise) {
    return view.renderPromise;
  }

  view.renderPromise = (async () => {
    try {
      const result = await renderPage(
        pdfDocument,
        view.pageNumber,
        view.element.clientWidth || PDF_PAGE_WIDTH,
      );
      view.canvasLayer.replaceChildren(result.canvas);
      view.pdfWidth = result.pdfWidth;
      view.pdfHeight = result.pdfHeight;
      view.element.style.aspectRatio = `${result.pdfWidth} / ${result.pdfHeight}`;
      view.element.classList.add("is-rendered");
      view.rendered = true;
      if (view.blocks.length) {
        renderTextBlocks(view, view.blocks);
      }
    } catch (error) {
      view.statusText.textContent = "This page could not be rendered.";
      view.retryButton.hidden = true;
      view.statusElement.hidden = false;
      showNotice("PDF render failed", error instanceof Error ? error.message : String(error));
    }
  })();

  return view.renderPromise;
}

const SVG_NS = "http://www.w3.org/2000/svg";

function computePercentLineBands(wordEntries) {
  if (!wordEntries.length) {
    return [];
  }
  const sorted = [...wordEntries].sort((a, b) => a.top - b.top || a.left - b.left);
  const bands = [];
  for (const w of sorted) {
    const wBottom = w.top + w.height;
    const wRight = w.left + w.width;
    let matched = null;
    for (const band of bands) {
      const bBottom = band.top + band.height;
      const overlap = Math.min(bBottom, wBottom) - Math.max(band.top, w.top);
      if (overlap >= Math.min(w.height, band.height) * 0.4) {
        matched = band;
        break;
      }
    }
    if (matched) {
      const mRight = Math.max(matched.left + matched.width, wRight);
      const mBottom = Math.max(matched.top + matched.height, wBottom);
      matched.left = Math.min(matched.left, w.left);
      matched.top = Math.min(matched.top, w.top);
      matched.width = Math.max(0.5, mRight - matched.left);
      matched.height = Math.max(1, mBottom - matched.top);
      matched.items.push(w);
    } else {
      bands.push({
        left: w.left,
        top: w.top,
        width: w.width,
        height: w.height,
        items: [w],
      });
    }
  }

  // Keep word boxes tight to their own glyph bounds (no downward word extension).
  // Attach an outer-bottom sentence hotzone strip directly beneath each word box,
  // and extend each line band over that strip so inter-line areas never trigger full-paragraph translation.
  bands.sort((a, b) => a.top - b.top);
  const gaps = [];
  for (let i = 0; i < bands.length - 1; i += 1) {
    const gap = bands[i + 1].top - (bands[i].top + bands[i].height);
    const maxH = Math.max(bands[i].height, bands[i + 1].height);
    if (gap > 0 && gap <= maxH * 1.6) {
      gaps.push(gap);
    }
  }
  gaps.sort((a, b) => a - b);
  const fallbackStripH = gaps.length
    ? Math.max(1.5, Math.min(8, gaps[Math.floor(gaps.length / 2)]))
    : Math.max(1.5, Math.min(6, (bands[0]?.height || 8) * 0.38));

  for (let i = 0; i < bands.length; i += 1) {
    const curr = bands[i];
    const next = i + 1 < bands.length ? bands[i + 1] : null;
    const currBottom = curr.top + curr.height;
    let stripBottom = Math.min(100, currBottom + fallbackStripH);
    if (next) {
      const gap = next.top - currBottom;
      const maxH = Math.max(curr.height, next.height);
      if (gap > 0 && gap <= maxH * 1.6) {
        stripBottom = next.top;
      }
    }
    let maxBandBottom = currBottom;
    for (const item of curr.items) {
      const szTop = item.top + item.height;
      const szBottom = Math.min(100, Math.max(szTop + 1, stripBottom));
      item.sentenceZone = {
        left: item.left,
        top: szTop,
        width: item.width,
        height: Math.max(0.5, szBottom - szTop),
      };
      if (szBottom > maxBandBottom) {
        maxBandBottom = szBottom;
      }
    }
    curr.height = Math.max(1, maxBandBottom - curr.top);
  }

  return bands;
}

function renderTextBlocks(view, blocks) {
  view.blocks = blocks;
  view.blockLayer.replaceChildren();

  for (const block of blocks) {
    if (block.page !== view.pageNumber) {
      continue;
    }

    const [x0, y0, x1, y1] = block.bbox;
    const minX = Math.min(x0, x1);
    const minY = Math.min(y0, y1);
    const maxX = Math.max(x0, x1);
    const maxY = Math.max(y0, y1);
    const blockSpanX = Math.max(maxX - minX, 1);
    const blockSpanY = Math.max(maxY - minY, 1);

    const left = clamp((minX / view.pdfWidth) * 100, 0, 100);
    const top = clamp((minY / view.pdfHeight) * 100, 0, 100);
    const right = clamp((maxX / view.pdfWidth) * 100, left, 100);
    const bottom = clamp((maxY / view.pdfHeight) * 100, top, 100);

    const area = document.createElement("div");
    area.className = "ocr-area has-hotzones";
    area.setAttribute("role", "group");
    area.dataset.blockId = block.block_id;
    area.dataset.pageNumber = String(block.page);
    area.style.left = `${left}%`;
    area.style.top = `${top}%`;
    area.style.width = `${Math.max(right - left, 1)}%`;
    area.style.height = `${Math.max(bottom - top, 1)}%`;
    area.setAttribute("aria-label", `Paragraph region on page ${block.page}`);

    // Paragraph trigger underneath text lines; inter-word gaps inside a line have no hotzone.
    const paraBtn = document.createElement("button");
    paraBtn.type = "button";
    paraBtn.className = "ocr-hotzone ocr-paragraph-hotzone";
    paraBtn.dataset.hoverMode = "paragraph";
    paraBtn.dataset.blockId = block.block_id;
    paraBtn.dataset.pageNumber = String(block.page);
    paraBtn.setAttribute("aria-label", `Translate full paragraph on page ${block.page}`);

    const wordRects = [];
    const wordButtons = [];
    const words = Array.isArray(block.words) ? block.words : [];
    words.forEach((wordItem, wordIndex) => {
      if (!wordItem?.text || !Array.isArray(wordItem.bbox) || wordItem.bbox.length < 4) {
        return;
      }
      const [wx0, wy0, wx1, wy1] = wordItem.bbox;
      const wLeft = clamp(((Math.min(wx0, wx1) - minX) / blockSpanX) * 100, 0, 100);
      const wTop = clamp(((Math.min(wy0, wy1) - minY) / blockSpanY) * 100, 0, 100);
      const wRight = clamp(((Math.max(wx0, wx1) - minX) / blockSpanX) * 100, wLeft, 100);
      const wBottom = clamp(((Math.max(wy0, wy1) - minY) / blockSpanY) * 100, wTop, 100);
      const wWidth = Math.max(wRight - wLeft, 0.5);
      const wHeight = Math.max(wBottom - wTop, 1);

      const wordBtn = document.createElement("button");
      wordBtn.type = "button";
      wordBtn.className = "ocr-hotzone ocr-word-hotzone";
      wordBtn.dataset.hoverMode = "word";
      wordBtn.dataset.word = wordItem.text;
      wordBtn.dataset.wordIndex = String(wordIndex);
      wordBtn.dataset.blockId = block.block_id;
      wordBtn.dataset.pageNumber = String(block.page);
      wordBtn.style.left = `${wLeft}%`;
      wordBtn.style.top = `${wTop}%`;
      wordBtn.style.width = `${wWidth}%`;
      wordBtn.style.height = `${wHeight}%`;
      wordBtn.setAttribute(
        "aria-label",
        `Translate word ${wordItem.text} on page ${block.page}`,
      );
      wordRects.push({
        left: wLeft,
        top: wTop,
        width: wWidth,
        height: wHeight,
        word: wordItem.text,
        wordIndex,
        button: wordBtn,
      });
      wordButtons.push(wordBtn);
    });

    const lineBands = computePercentLineBands(wordRects);
    const sentenceButtons = [];
    for (const item of wordRects) {
      const sz = item.sentenceZone;
      if (!sz || sz.height < 0.4) {
        continue;
      }
      const sentBtn = document.createElement("button");
      sentBtn.type = "button";
      sentBtn.className = "ocr-hotzone ocr-sentence-hotzone";
      sentBtn.dataset.hoverMode = "sentence";
      sentBtn.dataset.word = item.word;
      sentBtn.dataset.wordIndex = String(item.wordIndex);
      sentBtn.dataset.blockId = block.block_id;
      sentBtn.dataset.pageNumber = String(block.page);
      sentBtn.style.left = `${sz.left}%`;
      sentBtn.style.top = `${sz.top}%`;
      sentBtn.style.width = `${sz.width}%`;
      sentBtn.style.height = `${sz.height}%`;
      sentBtn.setAttribute(
        "aria-label",
        `Translate sentence containing ${item.word} on page ${block.page}`,
      );
      sentenceButtons.push(sentBtn);
    }

    const cutoutParts = ["M0,0H100V100H0Z"];
    const lineShields = [];
    for (const band of lineBands) {
      cutoutParts.push(
        `M${band.left.toFixed(2)},${band.top.toFixed(2)}h${band.width.toFixed(2)}v${band.height.toFixed(2)}h${(-band.width).toFixed(2)}Z`,
      );
      const shield = document.createElement("div");
      shield.className = "ocr-line-gap-shield";
      shield.setAttribute("aria-hidden", "true");
      shield.style.left = `${band.left}%`;
      shield.style.top = `${band.top}%`;
      shield.style.width = `${band.width}%`;
      shield.style.height = `${band.height}%`;
      lineShields.push(shield);
    }

    const paraSvg = document.createElementNS(SVG_NS, "svg");
    paraSvg.setAttribute("class", "ocr-paragraph-hotzone-svg");
    paraSvg.setAttribute("viewBox", "0 0 100 100");
    paraSvg.setAttribute("preserveAspectRatio", "none");
    paraSvg.setAttribute("aria-hidden", "true");
    const paraPath = document.createElementNS(SVG_NS, "path");
    paraPath.setAttribute("class", "ocr-paragraph-hotzone-path");
    paraPath.setAttribute("fill-rule", "evenodd");
    paraPath.setAttribute("d", cutoutParts.join(" "));
    paraSvg.append(paraPath);
    paraBtn.append(paraSvg);

    area.append(paraBtn, ...lineShields, ...sentenceButtons, ...wordButtons);
    view.blockLayer.append(area);
  }
}

async function ensurePageLayout(view) {
  if (!currentDocument?.document_id || view.layoutState === "ready") {
    return;
  }

  if (view.layoutPromise) {
    return view.layoutPromise;
  }

  view.layoutState = "loading";
  view.layoutPromise = (async () => {
    try {
      const response =
        typeof api.locateInteractiveBlocks === "function"
          ? await api.locateInteractiveBlocks(currentDocument.document_id, [view.pageNumber])
          : await api.locateTextBlocks(currentDocument.document_id, [view.pageNumber]);
      renderTextBlocks(view, response.blocks);
      view.layoutState = "ready";
      view.statusElement.hidden = true;
    } catch (error) {
      view.layoutState = "error";
      view.statusText.textContent = errorMessageFor(error);
      view.retryButton.hidden = false;
      view.statusElement.hidden = false;
      handleApiError(error);
    }
  })();

  return view.layoutPromise;
}

async function initializePdfPages() {
  if (!pdfDocument || !currentDocument) {
    return;
  }

  pageObserver?.disconnect();
  pageViews.clear();
  pdfPages.replaceChildren();

  const firstMetrics = await getPageMetrics(pdfDocument, 1);

  for (let pageNumber = 1; pageNumber <= currentDocument.page_count; pageNumber += 1) {
    const view = createPageView(pageNumber, firstMetrics);
    pageViews.set(pageNumber, view);
    pdfPages.append(view.element);
  }

  pageObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) {
          continue;
        }

        const pageNumber = Number(entry.target.dataset.pageNumber);
        const view = pageViews.get(pageNumber);
        if (!view) {
          continue;
        }

        void ensurePageRendered(view).then(() => ensurePageLayout(view));
      }
    },
    {
      root: pdfScroller,
      rootMargin: "700px 0px",
      threshold: 0.01,
    },
  );

  for (const view of pageViews.values()) {
    pageObserver.observe(view.element);
  }
}

async function openPdf(file) {
  if (!file) {
    return;
  }

  clearWelcomeError();

  const isPdf = allowedPdfTypes.has(file.type) || file.name.toLowerCase().endsWith(".pdf");
  if (!isPdf) {
    showWelcomeError("Choose a PDF file", "Only unencrypted PDF files are supported.");
    return;
  }

  uploadController?.abort();
  resetDocumentSession();
  uploadController = new AbortController();

  try {
    setOpeningState("Uploading document...");
    const documentMetadata = await api.uploadDocument(file, {
      signal: uploadController.signal,
    });

    setOpeningState("Rendering document...");
    const loadedPdf = await loadPdf(file);

    currentFile = file;
    currentDocument = documentMetadata;
    pdfDocument = loadedPdf;
    showHome();
    await initializePdfPages();
    void refreshHealth();
  } catch (error) {
    resetDocumentSession();
    handleApiError(error, { context: "upload" });
  } finally {
    uploadController = null;
    setOpeningState("");
  }
}

function resetTestButton() {
  testButton.dataset.state = "idle";
  testButton.disabled = false;
  testButton.setAttribute("aria-label", "Test translation configuration");
}

async function runProviderTest() {
  window.clearTimeout(testTimer);
  clearNotice();
  testButton.dataset.state = "wifi";
  testButton.disabled = true;
  testButton.setAttribute("aria-label", "Testing Wi-Fi connection");

  await delay(420);
  testButton.dataset.state = "testing";
  testButton.setAttribute("aria-label", "Testing translation configuration");

  try {
    await persistProviderSettings();
    const result = await api.testProvider(buildProviderOverride());
    testButton.dataset.state = "success";
    testButton.setAttribute("aria-label", `Connection successful: ${result.model}`);
    await applyModelCapabilities(result);
  } catch (error) {
    testButton.dataset.state = "error";
    testButton.setAttribute("aria-label", errorMessageFor(error));
    resetModelCapabilities();
    handleApiError(error);
  }

  testTimer = window.setTimeout(resetTestButton, 1800);
}

function setPdfZoom(nextZoom, clientX, clientY) {
  const previousZoom = pdfZoom;
  const clampedZoom = clamp(nextZoom, MIN_PDF_ZOOM, MAX_PDF_ZOOM);

  if (Math.abs(clampedZoom - previousZoom) < 0.001) {
    return;
  }

  const rect = pdfScroller.getBoundingClientRect();
  const anchorX = clientX == null ? rect.width / 2 : clientX - rect.left;
  const anchorY = clientY == null ? rect.height / 2 : clientY - rect.top;
  const contentX = (pdfScroller.scrollLeft + anchorX) / previousZoom;
  const contentY = (pdfScroller.scrollTop + anchorY) / previousZoom;

  pdfZoom = clampedZoom;
  pdfPages.style.setProperty("--pdf-zoom", String(pdfZoom));

  window.requestAnimationFrame(() => {
    pdfScroller.scrollLeft = contentX * pdfZoom - anchorX;
    pdfScroller.scrollTop = contentY * pdfZoom - anchorY;
    updatePageIndicator();
  });
}

function resetPdfZoom() {
  pdfZoom = 1;
  pdfPages.style.setProperty("--pdf-zoom", "1");
  pdfScroller.scrollLeft = 0;
  pdfScroller.scrollTop = 0;
}

function updatePageIndicator() {
  const pageCount = getPageCount();
  let currentPage = 1;

  if (pageViews.size) {
    const viewportTop = pdfScroller.getBoundingClientRect().top + 8;
    for (const view of pageViews.values()) {
      if (view.element.getBoundingClientRect().top <= viewportTop) {
        currentPage = view.pageNumber;
      } else {
        break;
      }
    }
  } else {
    currentPage = clamp(
      Math.floor(pdfScroller.scrollTop / (PDF_PAGE_STEP * pdfZoom)) + 1,
      1,
      pageCount,
    );
  }

  pageIndicator.textContent = `${currentPage} / ${pageCount}`;
  pageIndicator.setAttribute("aria-label", `Current page ${currentPage} of ${pageCount}`);
}

function setPointerPosition(x, y) {
  pointerPosition = { x, y };

  const viewportPadding = 8;
  const pointerOffset = 12;
  const activeElement =
    homeView.dataset.ocrState === "done" ? translationBubble : pointerLoadingIndicator;
  const width = activeElement.offsetWidth || 47;
  const height = activeElement.offsetHeight || 66;

  let left = x + pointerOffset;
  let top = y + pointerOffset;

  if (left + width > window.innerWidth - viewportPadding) {
    left = window.innerWidth - width - viewportPadding;
  }
  if (top + height > window.innerHeight - viewportPadding) {
    top = y - height - pointerOffset;
  }

  pointerTranslationLayer.style.setProperty("--pointer-x", `${Math.max(viewportPadding, left)}px`);
  pointerTranslationLayer.style.setProperty("--pointer-y", `${Math.max(viewportPadding, top)}px`);
}

function setOcrState(state) {
  homeView.dataset.ocrState = state;
  if (state === "loading" || state === "done") {
    window.requestAnimationFrame(() => setPointerPosition(pointerPosition.x, pointerPosition.y));
  }
}

function clearHoverHighlight() {
  activeHoverTrigger?.classList.remove("is-active");
  activeOcrArea?.classList.remove("is-edge-active");
}

function applyHoverHighlight(trigger) {
  clearHoverHighlight();
  if (!trigger) {
    activeHoverTrigger = null;
    activeOcrArea = null;
    activeLogicalTargetId = "";
    return;
  }
  activeHoverTrigger = trigger;
  activeOcrArea = trigger.closest(".ocr-area") || trigger;
  activeLogicalTargetId = logicalHoverTargetId(trigger);
  const mode = trigger.dataset.hoverMode || "paragraph";
  if (mode === "word" || mode === "sentence") {
    trigger.classList.add("is-active");
  } else {
    activeOcrArea.classList.add("is-edge-active");
  }
}

function resolveHoverTrigger(target) {
  if (!(target instanceof Element)) {
    return null;
  }
  const hotzone = target.closest(".ocr-hotzone");
  if (hotzone) {
    return hotzone;
  }
  return target.closest(".ocr-area:not(.has-hotzones)");
}

function logicalHoverTargetId(trigger) {
  if (!trigger) {
    return "";
  }
  const blockId = trigger.dataset.blockId || "demo";
  const mode = trigger.dataset.hoverMode || "paragraph";
  if (mode === "word" || mode === "sentence") {
    return `${blockId}:${mode}:${trigger.dataset.wordIndex || "0"}:${trigger.dataset.word || ""}`;
  }
  return `${blockId}:paragraph`;
}

function formatBubbleContent(mode, _word, translatedText) {
  translationBubble.dataset.mode = mode;
  return translatedText;
}

function endOcrInteraction() {
  window.clearTimeout(hoverDwellTimer);
  hoverDwellTimer = null;
  window.clearTimeout(hoverExitTimer);
  window.clearTimeout(ocrTimer);
  translationController?.abort();
  translationController = null;
  activeRequestKey = "";
  clearHoverHighlight();
  activeHoverTrigger = null;
  activeOcrArea = null;
  activeLogicalTargetId = "";
  delete translationBubble.dataset.mode;
  setOcrState("");
}

function translationRequestKey(trigger) {
  const blockId = trigger.dataset.blockId;
  const mode = trigger.dataset.hoverMode || "paragraph";
  const word = mode === "word" || mode === "sentence" ? trigger.dataset.word || "" : "";
  if (!currentDocument?.document_id || !blockId) {
    return `demo-translation:${mode}:${word}`;
  }
  return [
    currentDocument.document_id,
    blockId,
    mode,
    word,
    selectedLanguage || "no-language",
    providerCacheSignature(),
  ].join(":");
}

async function performTranslation(trigger, x, y, requestKey) {
  window.clearTimeout(hoverExitTimer);
  window.clearTimeout(ocrTimer);
  translationController?.abort();
  const localController = new AbortController();
  translationController = localController;
  activeRequestKey = requestKey;
  applyHoverHighlight(trigger);
  setPointerPosition(x, y);
  setOcrState("loading");

  const blockId = trigger.dataset.blockId;
  const mode = trigger.dataset.hoverMode || "paragraph";
  const word = mode === "word" || mode === "sentence" ? (trigger.dataset.word || "").trim() : "";

  if (!blockId || !currentDocument?.document_id) {
    ocrTimer = window.setTimeout(() => {
      if (activeRequestKey !== requestKey) {
        return;
      }
      const demoText =
        mode === "word" && word
          ? "语境词义示例"
          : "Large pre-trained language models can retain factual knowledge, but their ability to update and inspect it remains limited.";
      translationBubbleText.textContent = formatBubbleContent(mode, word, demoText);
      setOcrState("done");
    }, 650);
    return;
  }

  if (!selectedLanguage) {
    setOcrState("");
    showNotice("Choose a language", "Select a target language before translating.", "invalid_request");
    setLanguageMenuOpen(true);
    return;
  }

  try {
    const response =
      typeof api.translateContextual === "function"
        ? await api.translateContextual(
            currentDocument.document_id,
            {
              blockIds: [blockId],
              targetLanguage: selectedLanguage,
              mode,
              word: mode === "word" || mode === "sentence" ? word : null,
              provider: buildProviderOverride(),
            },
            { signal: localController.signal },
          )
        : await api.translateTextBlocks(
            currentDocument.document_id,
            {
              blockIds: [blockId],
              targetLanguage: selectedLanguage,
              provider: buildProviderOverride(),
            },
            { signal: localController.signal },
          );
    const translation = response.translations.find((item) => item.block_id === blockId);
    const translatedText = translation?.text || "No translation returned.";
    translationCache.set(requestKey, translatedText);

    if (localController.signal.aborted || activeRequestKey !== requestKey) {
      return;
    }
    translationBubbleText.textContent = formatBubbleContent(mode, word, translatedText);
    clearNotice();
    setOcrState("done");
  } catch (error) {
    if (error?.code === "request_aborted" || localController.signal.aborted) {
      return;
    }
    if (activeRequestKey !== requestKey) {
      return;
    }

    translationBubble.dataset.mode = "paragraph";
    translationBubbleText.textContent = errorMessageFor(error);
    setOcrState("done");

    if (error?.code === "block_not_found") {
      const pageNumber = Number(trigger.dataset.pageNumber);
      const pageView = pageViews.get(pageNumber);
      if (pageView) {
        pageView.layoutState = "idle";
        pageView.layoutPromise = null;
        pageView.blockLayer.replaceChildren();
        void ensurePageLayout(pageView);
      }
    }

    handleApiError(error);
  }
}

function startTranslationInteraction(trigger, x, y) {
  window.clearTimeout(hoverExitTimer);
  const key = translationRequestKey(trigger);
  const mode = trigger.dataset.hoverMode || "paragraph";
  const word = mode === "word" || mode === "sentence" ? (trigger.dataset.word || "").trim() : "";
  const cachedTranslation = translationCache.get(key);
  if (cachedTranslation !== undefined) {
    translationController?.abort();
    translationController = null;
    activeRequestKey = key;
    applyHoverHighlight(trigger);
    setPointerPosition(x, y);
    translationBubbleText.textContent = formatBubbleContent(mode, word, cachedTranslation);
    clearNotice();
    setOcrState("done");
    return Promise.resolve(cachedTranslation);
  }

  return translationRequests.run(key, () =>
    performTranslation(trigger, x, y, key),
  );
}

function openWithExternalApplication() {
  if (!currentFile) {
    return;
  }

  const objectUrl = URL.createObjectURL(currentFile);
  window.open(objectUrl, "_blank", "noopener,noreferrer");
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 60000);
}

function downloadCurrentPdf() {
  if (!currentFile) {
    return;
  }

  const objectUrl = URL.createObjectURL(currentFile);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = currentFile.name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

openPdfButton.addEventListener("click", () => pdfInput.click());

pdfInput.addEventListener("change", () => {
  void openPdf(pdfInput.files?.[0]);
  pdfInput.value = "";
});

for (const eventName of ["dragenter", "dragover"]) {
  document.addEventListener(eventName, (event) => {
    event.preventDefault();
    openPdfButton.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  document.addEventListener(eventName, (event) => {
    event.preventDefault();
    openPdfButton.classList.remove("is-dragging");
  });
}

document.addEventListener("drop", (event) => {
  if (app.dataset.view !== "welcome") {
    return;
  }
  void openPdf(event.dataTransfer?.files?.[0]);
});

sidebarToggle.addEventListener("click", () => {
  setLanguageMenuOpen(false);
  setSidebarCollapsed(!sidebar.classList.contains("is-panel-closed"));
});

languageToggle.addEventListener("click", () => {
  setLanguageMenuOpen(languageMenu.dataset.open !== "true");
});

languageMenu.addEventListener("click", (event) => {
  const item = event.target.closest(".language-item");
  if (item) {
    selectLanguage(item);
  }
});

document.addEventListener("click", (event) => {
  if (
    languageMenu.dataset.open === "true" &&
    !languageMenu.contains(event.target) &&
    !languageToggle.contains(event.target)
  ) {
    setLanguageMenuOpen(false);
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    setLanguageMenuOpen(false);
    if (activeOcrArea || homeView.dataset.ocrState) {
      endOcrInteraction();
    }
  }
});

rememberApiKeySwitch.addEventListener("click", async () => {
  const selected = rememberApiKeySwitch.getAttribute("aria-checked") === "true";
  rememberApiKeySwitch.setAttribute("aria-checked", String(!selected));
  await persistProviderSettings();
});

endpointInput.addEventListener("input", () => {
  void invalidateModelCapabilities();
  void persistProviderSettings();
});

modelInput.addEventListener("input", () => {
  void invalidateModelCapabilities();
  void persistProviderSettings();
});

apiKeyInput.addEventListener("change", () => {
  void persistProviderSettings();
});

translationFontSizeSelect.addEventListener("change", () => {
  const fontSize = Number(translationFontSizeSelect.value);
  applyTranslationFontSize(fontSize);
  void preferenceStorage.saveTranslationFontSize(fontSize);
});

advancedSettingsToggle.addEventListener("click", () => {
  setAdvancedSettingsOpen(advancedSettingsToggle.getAttribute("aria-expanded") !== "true");
});

reasoningSwitch.addEventListener("click", () => {
  if (reasoningSwitch.getAttribute("aria-disabled") === "true") {
    showReasoningUnsupportedNotice();
    return;
  }

  advancedSettings.reasoningEnabled = !advancedSettings.reasoningEnabled;
  advancedSettings.reasoningTouched = true;
  hideReasoningSuggestion();
  translationCache.clear();
  refreshReasoningControls();
  void persistAdvancedSettings();
});

thinkingEffortSelect.addEventListener("pointerdown", (event) => {
  if (thinkingEffortSelect.getAttribute("aria-disabled") === "true") {
    event.preventDefault();
    showReasoningUnsupportedNotice();
  }
});

thinkingEffortSelect.addEventListener("click", (event) => {
  if (thinkingEffortSelect.getAttribute("aria-disabled") === "true") {
    event.preventDefault();
    showReasoningUnsupportedNotice();
  }
});

thinkingEffortSelect.addEventListener("change", () => {
  if (thinkingEffortSelect.getAttribute("aria-disabled") === "true") {
    return;
  }
  advancedSettings.thinkingEffort = thinkingEffortSelect.value;
  translationCache.clear();
  void persistAdvancedSettings();
});

settingsForm.addEventListener("submit", (event) => {
  event.preventDefault();
});

testButton.addEventListener("click", () => {
  void runProviderTest();
});

openExternalButton.addEventListener("click", openWithExternalApplication);
downloadButton.addEventListener("click", downloadCurrentPdf);

warningTooltip.addEventListener("click", () => {
  setSidebarCollapsed(false);
  setLanguageMenuOpen(false);

  if (warningTooltip.dataset.code === "provider_output_truncated") {
    setAdvancedSettingsOpen(true, { focusReasoning: true });
    return;
  }

  apiKeyInput.focus();
});

const WORD_HOVER_DWELL_MS = 0;
const HOVER_DWELL_MS = 500;
const STICKY_WORD_MARGIN_X = 24;
const STICKY_WORD_MARGIN_Y = 14;
const STICKY_PARA_MARGIN = 18;

function isWithinStickyTriggerMargin(x, y, trigger) {
  if (!trigger || !trigger.isConnected) {
    return false;
  }
  const rect = trigger.getBoundingClientRect();
  const mode = trigger.dataset.hoverMode || "paragraph";
  const marginX = mode === "paragraph" ? STICKY_PARA_MARGIN : STICKY_WORD_MARGIN_X;
  const marginY = mode === "paragraph" ? STICKY_PARA_MARGIN : STICKY_WORD_MARGIN_Y;
  return (
    x >= rect.left - marginX &&
    x <= rect.right + marginX &&
    y >= rect.top - marginY &&
    y <= rect.bottom + marginY
  );
}

function scheduleHoverTranslationInteraction(trigger, x, y) {
  window.clearTimeout(hoverDwellTimer);
  hoverDwellTimer = null;
  window.clearTimeout(hoverExitTimer);
  translationController?.abort();
  translationController = null;
  activeRequestKey = "";
  applyHoverHighlight(trigger);
  setPointerPosition(x, y);
  setOcrState("");

  const mode = trigger.dataset.hoverMode || "paragraph";
  const dwellMs = mode === "word" ? WORD_HOVER_DWELL_MS : HOVER_DWELL_MS;
  if (dwellMs <= 0) {
    void startTranslationInteraction(trigger, x, y);
    return;
  }

  const targetId = logicalHoverTargetId(trigger);
  hoverDwellTimer = window.setTimeout(() => {
    hoverDwellTimer = null;
    if (activeLogicalTargetId !== targetId || !trigger.isConnected) {
      return;
    }
    void startTranslationInteraction(trigger, pointerPosition.x, pointerPosition.y);
  }, dwellMs);
}

pdfPages.addEventListener("pointerover", (event) => {
  const trigger = resolveHoverTrigger(event.target);
  if (!trigger) {
    return;
  }
  window.clearTimeout(hoverExitTimer);
  const nextLogicalId = logicalHoverTargetId(trigger);
  if (nextLogicalId && nextLogicalId === activeLogicalTargetId) {
    applyHoverHighlight(trigger);
    setPointerPosition(event.clientX, event.clientY);
    return;
  }
  scheduleHoverTranslationInteraction(trigger, event.clientX, event.clientY);
});

document.addEventListener("pointermove", (event) => {
  if (!activeHoverTrigger) {
    return;
  }
  const hoveredTrigger = resolveHoverTrigger(event.target);
  if (hoveredTrigger) {
    window.clearTimeout(hoverExitTimer);
    setPointerPosition(event.clientX, event.clientY);
    return;
  }
  const isEngaged =
    homeView.dataset.ocrState === "loading" || homeView.dataset.ocrState === "done";
  if (
    isEngaged &&
    isWithinStickyTriggerMargin(event.clientX, event.clientY, activeHoverTrigger)
  ) {
    window.clearTimeout(hoverExitTimer);
    setPointerPosition(event.clientX, event.clientY);
    return;
  }
  window.clearTimeout(hoverDwellTimer);
  hoverDwellTimer = null;
  window.clearTimeout(hoverExitTimer);
  hoverExitTimer = window.setTimeout(() => {
    endOcrInteraction();
  }, isEngaged ? 45 : 0);
});

pdfPages.addEventListener("pointerout", (event) => {
  const trigger = resolveHoverTrigger(event.target);
  if (!trigger) {
    return;
  }
  const nextTrigger = resolveHoverTrigger(event.relatedTarget);
  if (nextTrigger) {
    return;
  }
  const isEngaged =
    homeView.dataset.ocrState === "loading" || homeView.dataset.ocrState === "done";
  if (
    isEngaged &&
    isWithinStickyTriggerMargin(event.clientX, event.clientY, activeHoverTrigger)
  ) {
    window.clearTimeout(hoverExitTimer);
    setPointerPosition(event.clientX, event.clientY);
    return;
  }
  window.clearTimeout(hoverDwellTimer);
  hoverDwellTimer = null;
  window.clearTimeout(hoverExitTimer);
  hoverExitTimer = window.setTimeout(() => {
    endOcrInteraction();
  }, isEngaged ? 45 : 0);
});

pdfPages.addEventListener("focusin", (event) => {
  const trigger = resolveHoverTrigger(event.target);
  if (!trigger) {
    return;
  }
  const rect = trigger.getBoundingClientRect();
  void startTranslationInteraction(trigger, rect.right, rect.bottom);
});

pdfPages.addEventListener("focusout", (event) => {
  const trigger = resolveHoverTrigger(event.target);
  const nextTrigger = resolveHoverTrigger(event.relatedTarget);
  if (trigger && (!nextTrigger || logicalHoverTargetId(nextTrigger) !== activeLogicalTargetId)) {
    endOcrInteraction();
  }
});

pdfScroller.addEventListener(
  "wheel",
  (event) => {
    if (!event.ctrlKey && !event.metaKey) {
      return;
    }

    event.preventDefault();
    const delta = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? event.deltaY * 16 : event.deltaY;
    const factor = Math.exp(-delta * 0.0025);
    setPdfZoom(pdfZoom * factor, event.clientX, event.clientY);
  },
  { passive: false },
);

pdfScroller.addEventListener("scroll", updatePageIndicator);

document.addEventListener("keydown", (event) => {
  if (!event.ctrlKey && !event.metaKey) {
    return;
  }

  let command = null;
  if (event.key === "=" || event.key === "+") {
    command = "in";
  } else if (event.key === "-" || event.key === "_") {
    command = "out";
  } else if (event.key === "0") {
    command = "reset";
  }

  if (!command || app.dataset.view !== "home") {
    return;
  }

  event.preventDefault();
  if (command === "reset") {
    resetPdfZoom();
  } else {
    setPdfZoom(command === "in" ? pdfZoom * 1.15 : pdfZoom / 1.15);
  }
  updatePageIndicator();
});

setSidebarCollapsed(true);
setLanguageMenuOpen(false);
restoreSelectedLanguage();
void initializePreferences();

if (new URLSearchParams(window.location.search).get("view") === "home") {
  currentDocument = {
    filename: "name_of_file.pdf",
    page_count: DEMO_PAGE_COUNT,
  };
  showHome();
  showNotice("Warning", "Need API to translate!", "provider_not_configured");
}
