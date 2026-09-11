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
const warningTooltip = document.querySelector("#warningTooltip");
const apiKeyInput = document.querySelector("#apiKeyInput");
const testButton = document.querySelector("#testButton");
const formulaSwitch = document.querySelector("#formulaSwitch");
const ocrArea = document.querySelector("#ocrArea");
const pointerTranslationLayer = document.querySelector("#pointerTranslationLayer");
const pointerLoadingIndicator = document.querySelector("#pointerLoadingIndicator");
const translationBubble = document.querySelector("#translationBubble");
const pdfScroller = document.querySelector("#pdfScroller");
const pdfPages = document.querySelector(".pdf-pages");
const settingsForm = document.querySelector("#sidebarPanel");

const allowedPdfTypes = new Set(["application/pdf"]);
const READER_PAGE_COUNT = 70;
const PDF_PAGE_STEP = 788;
const MIN_PDF_ZOOM = 0.5;
const MAX_PDF_ZOOM = 2.5;
let currentFile = null;
let pdfZoom = 1;
let testTimer;
let ocrTimer;
let pointerPosition = { x: 0, y: 0 };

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
      const activeItem = languageMenu.querySelector("[aria-current='true']") ?? languageMenu.querySelector(".language-item");
      activeItem?.focus();
    });
  }
}

function selectLanguage(button) {
  languageMenu.querySelectorAll(".language-item").forEach((item) => {
    item.removeAttribute("aria-current");
  });
  button.setAttribute("aria-current", "true");
  setSelectedLanguage(button.dataset.language, true);
  setLanguageMenuOpen(false);
  languageToggle.focus();
}

function setSelectedLanguage(language, persist) {
  selectedLanguageLabel.textContent = language;
  languageToggle.setAttribute("aria-label", `Translation language: ${language}`);
  languageMenu.querySelectorAll(".language-item").forEach((item) => {
    if (item.dataset.language === language) {
      item.setAttribute("aria-current", "true");
    } else {
      item.removeAttribute("aria-current");
    }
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
    const language = storedLanguage === "Chinese (Simplified)" ? "Simplified Chinese" : storedLanguage;
    if (language) {
      setSelectedLanguage(language, false);
      window.localStorage.setItem("fusionpdf.language", language);
    }
  } catch {
    // Keep the default label when storage is unavailable.
  }
}

function showHome(file) {
  const safeName = file?.name || "name_of_file.pdf";
  currentFile = file instanceof File ? file : null;
  fileName.textContent = safeName;
  documentName.title = safeName;
  openingState.hidden = true;
  welcomeView.hidden = true;
  homeView.hidden = false;
  pageIndicator.hidden = false;
  openExternalButton.hidden = false;
  downloadButton.hidden = false;
  openExternalButton.disabled = false;
  downloadButton.disabled = false;
  app.dataset.view = "home";
  setOcrState("");
  resetPdfZoom();
  updatePageIndicator();
}

function openPdf(file) {
  if (!file) {
    return;
  }

  const isPdf = allowedPdfTypes.has(file.type) || file.name.toLowerCase().endsWith(".pdf");
  if (!isPdf) {
    openPdfButton.hidden = false;
    fileName.textContent = "Choose a PDF file";
    openPdfButton.setAttribute("aria-invalid", "true");
    return;
  }

  openPdfButton.removeAttribute("aria-invalid");
  openPdfButton.hidden = true;
  fileName.textContent = file.name;
  documentName.title = file.name;
  openingState.hidden = false;
  window.setTimeout(() => showHome(file), 420);
}

function resetTestButton() {
  testButton.dataset.state = "idle";
  testButton.disabled = false;
  testButton.setAttribute("aria-label", "Test translation configuration");
}

function setPdfZoom(nextZoom, clientX, clientY) {
  const previousZoom = pdfZoom;
  const clampedZoom = Math.min(MAX_PDF_ZOOM, Math.max(MIN_PDF_ZOOM, nextZoom));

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
  const currentPage = Math.min(
    READER_PAGE_COUNT,
    Math.max(1, Math.floor(pdfScroller.scrollTop / (PDF_PAGE_STEP * pdfZoom)) + 1),
  );
  pageIndicator.textContent = `${currentPage} / ${READER_PAGE_COUNT}`;
  pageIndicator.setAttribute("aria-label", `Current page ${currentPage} of ${READER_PAGE_COUNT}`);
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
  openPdf(pdfInput.files?.[0]);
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
  openPdf(event.dataTransfer?.files?.[0]);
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

formulaSwitch.addEventListener("click", () => {
  const selected = formulaSwitch.getAttribute("aria-checked") === "true";
  formulaSwitch.setAttribute("aria-checked", String(!selected));
});

settingsForm.addEventListener("submit", (event) => {
  event.preventDefault();
});

testButton.addEventListener("click", () => {
  window.clearTimeout(testTimer);
  testButton.dataset.state = "wifi";
  testButton.disabled = true;
  testButton.setAttribute("aria-label", "Testing Wi-Fi connection");

  testTimer = window.setTimeout(() => {
    testButton.dataset.state = "testing";
    testButton.setAttribute("aria-label", "Testing translation configuration");

    testTimer = window.setTimeout(() => {
      const isConfigured =
        document.querySelector("#endpointInput").value.trim() &&
        apiKeyInput.value.trim() &&
        document.querySelector("#modelInput").value.trim();

      testButton.dataset.state = isConfigured ? "success" : "error";
      testButton.setAttribute(
        "aria-label",
        isConfigured ? "Connection successful" : "Authentication failed. Check your API key.",
      );

      testTimer = window.setTimeout(resetTestButton, 1800);
    }, 900);
  }, 420);
});

openExternalButton.addEventListener("click", openWithExternalApplication);
downloadButton.addEventListener("click", downloadCurrentPdf);

warningTooltip.addEventListener("click", () => {
  setSidebarCollapsed(false);
  setLanguageMenuOpen(false);
  apiKeyInput.focus();
});

ocrArea.addEventListener("pointerenter", (event) => {
  window.clearTimeout(ocrTimer);
  setPointerPosition(event.clientX, event.clientY);
  setOcrState("loading");
  ocrTimer = window.setTimeout(() => {
    setOcrState("done");
  }, 650);
});

ocrArea.addEventListener("pointermove", (event) => {
  if (homeView.dataset.ocrState) {
    setPointerPosition(event.clientX, event.clientY);
  }
});

ocrArea.addEventListener("pointerleave", () => {
  window.clearTimeout(ocrTimer);
  setOcrState("");
});

ocrArea.addEventListener("focus", () => {
  const rect = ocrArea.getBoundingClientRect();
  setPointerPosition(rect.right, rect.bottom);
  setOcrState("loading");
  ocrTimer = window.setTimeout(() => setOcrState("done"), 650);
});

ocrArea.addEventListener("blur", () => {
  window.clearTimeout(ocrTimer);
  setOcrState("");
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

if (new URLSearchParams(window.location.search).get("view") === "home") {
  showHome({ name: "name_of_file.pdf" });
}
