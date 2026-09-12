import * as pdfjsLib from "./vendor/pdfjs/pdf.min.mjs";

const moduleBaseUrl = new URL(".", import.meta.url);

pdfjsLib.GlobalWorkerOptions.workerSrc = new URL(
  "vendor/pdfjs/pdf.worker.min.mjs",
  moduleBaseUrl,
).href;

export async function loadPdf(file) {
  const bytes = await file.arrayBuffer();
  return pdfjsLib.getDocument({
    data: new Uint8Array(bytes),
    cMapUrl: new URL("vendor/pdfjs/cmaps/", moduleBaseUrl).href,
    cMapPacked: true,
    standardFontDataUrl: new URL("vendor/pdfjs/standard_fonts/", moduleBaseUrl).href,
    isEvalSupported: false,
  }).promise;
}

export async function getPageMetrics(pdfDocument, pageNumber) {
  const page = await pdfDocument.getPage(pageNumber);
  const viewport = page.getViewport({ scale: 1 });
  return {
    page,
    width: viewport.width,
    height: viewport.height,
  };
}

export async function renderPage(pdfDocument, pageNumber, cssWidth) {
  const page = await pdfDocument.getPage(pageNumber);
  const baseViewport = page.getViewport({ scale: 1 });
  const scale = cssWidth / baseViewport.width;
  const viewport = page.getViewport({ scale });
  const pixelRatio = window.devicePixelRatio || 1;
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d", { alpha: false });

  canvas.width = Math.ceil(viewport.width * pixelRatio);
  canvas.height = Math.ceil(viewport.height * pixelRatio);
  canvas.style.width = `${viewport.width}px`;
  canvas.style.height = `${viewport.height}px`;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `PDF page ${pageNumber}`);

  await page.render({
    canvasContext: context,
    viewport,
    transform: pixelRatio === 1 ? undefined : [pixelRatio, 0, 0, pixelRatio, 0, 0],
  }).promise;

  return {
    canvas,
    height: viewport.height,
    width: viewport.width,
    pdfWidth: baseViewport.width,
    pdfHeight: baseViewport.height,
  };
}
