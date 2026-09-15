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
let pointerPosition = { x: 0, y: 0 };
let activeOcrArea = null;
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
  activeOcrArea = null;
  translationController?.abort();
  translationController = null;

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

function renderTextBlocks(view, blocks) {
  view.blocks = blocks;
  view.blockLayer.replaceChildren();

  for (const block of blocks) {
    if (block.page !== view.pageNumber) {
      continue;
    }

    const [x0, y0, x1, y1] = block.bbox;
    const left = clamp((Math.min(x0, x1) / view.pdfWidth) * 100, 0, 100);
    const top = clamp((Math.min(y0, y1) / view.pdfHeight) * 100, 0, 100);
    const right = clamp((Math.max(x0, x1) / view.pdfWidth) * 100, left, 100);
    const bottom = clamp((Math.max(y0, y1) / view.pdfHeight) * 100, top, 100);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "ocr-area";
    button.dataset.blockId = block.block_id;
    button.dataset.pageNumber = String(block.page);
    button.style.left = `${left}%`;
    button.style.top = `${top}%`;
    button.style.width = `${Math.max(right - left, 1)}%`;
    button.style.height = `${Math.max(bottom - top, 1)}%`;
    button.setAttribute("aria-label", `Translate paragraph on page ${block.page}`);
    view.blockLayer.append(button);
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
      const response = await api.locateTextBlocks(
        currentDocument.document_id,
        [view.pageNumber],
      );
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

function endOcrInteraction() {
  window.clearTimeout(ocrTimer);
  translationController?.abort();
  translationController = null;
  activeOcrArea = null;
  setOcrState("");
}

function translationRequestKey(area) {
  if (!currentDocument?.document_id || !area.dataset.blockId) {
    return "demo-translation";
  }
  return [
    currentDocument.document_id,
    area.dataset.blockId,
    selectedLanguage || "no-language",
    providerCacheSignature(),
  ].join(":");
}

async function performTranslation(area, x, y, requestKey) {
  window.clearTimeout(ocrTimer);
  translationController?.abort();
  translationController = new AbortController();
  activeOcrArea = area;
  setPointerPosition(x, y);
  setOcrState("loading");

  const blockId = area.dataset.blockId;
  if (!blockId || !currentDocument?.document_id) {
    ocrTimer = window.setTimeout(() => {
      translationBubbleText.textContent =
        "Large pre-trained language models can retain factual knowledge, but their ability to update and inspect it remains limited.";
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
    const response = await api.translateTextBlocks(
      currentDocument.document_id,
      {
        blockIds: [blockId],
        targetLanguage: selectedLanguage,
        provider: buildProviderOverride(),
      },
      { signal: translationController.signal },
    );
    const translation = response.translations.find((item) => item.block_id === blockId);
    const translatedText = translation?.text || "No translation returned.";
    translationCache.set(requestKey, translatedText);
    translationBubbleText.textContent = translatedText;
    clearNotice();
    setOcrState("done");
  } catch (error) {
    if (error?.code === "request_aborted") {
      return;
    }

    translationBubbleText.textContent = errorMessageFor(error);
    setOcrState("done");

    if (error?.code === "block_not_found") {
      const pageNumber = Number(area.dataset.pageNumber);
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

function startTranslationInteraction(area, x, y) {
  const key = translationRequestKey(area);
  const cachedTranslation = translationCache.get(key);
  if (cachedTranslation !== undefined) {
    activeOcrArea = area;
    setPointerPosition(x, y);
    translationBubbleText.textContent = cachedTranslation;
    clearNotice();
    setOcrState("done");
    return Promise.resolve(cachedTranslation);
  }

  return translationRequests.run(key, () =>
    performTranslation(area, x, y, key),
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

pdfPages.addEventListener("pointerover", (event) => {
  const area = event.target.closest(".ocr-area");
  if (!area || area.contains(event.relatedTarget)) {
    return;
  }
  void startTranslationInteraction(area, event.clientX, event.clientY);
});

pdfPages.addEventListener("pointermove", (event) => {
  if (activeOcrArea) {
    setPointerPosition(event.clientX, event.clientY);
  }
});

pdfPages.addEventListener("pointerout", (event) => {
  const area = event.target.closest(".ocr-area");
  if (area && area === activeOcrArea && !area.contains(event.relatedTarget)) {
    endOcrInteraction();
  }
});

pdfPages.addEventListener("focusin", (event) => {
  const area = event.target.closest(".ocr-area");
  if (!area) {
    return;
  }
  const rect = area.getBoundingClientRect();
  void startTranslationInteraction(area, rect.right, rect.bottom);
});

pdfPages.addEventListener("focusout", (event) => {
  if (event.target.closest(".ocr-area") === activeOcrArea) {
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
