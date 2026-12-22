import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const contentSource = readFileSync(
  new URL("../content/web-translator.js", import.meta.url),
  "utf8",
);
const popupHtml = readFileSync(new URL("../popup.html", import.meta.url), "utf8");
const backgroundSource = readFileSync(
  new URL("../background.js", import.meta.url),
  "utf8",
);

function loadWebCore() {
  const noop = () => {};
  const fakeEl = () => ({
    style: { setProperty: noop },
    dataset: {},
    setAttribute: noop,
    append: noop,
    replaceChildren: noop,
    querySelector: () => fakeEl(),
    attachShadow: () => ({
      append: noop,
      querySelector: () => fakeEl(),
    }),
    content: { cloneNode: () => ({}) },
    isConnected: true,
  });

  const sandbox = {
    window: {
      addEventListener: noop,
      requestAnimationFrame: noop,
      setTimeout: () => 1,
      clearTimeout: noop,
      innerWidth: 1280,
      innerHeight: 800,
      location: { href: "https://example.org/article" },
    },
    document: {
      documentElement: fakeEl(),
      body: fakeEl(),
      title: "Example Article",
      createElement: () => fakeEl(),
      querySelector: () => null,
      addEventListener: noop,
    },
    MutationObserver: class {
      observe() {}
    },
    Element: class {},
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(contentSource, sandbox);
  return sandbox.__FUSIONPDF_WEB_CORE__;
}

test("website content script tokenizes Latin and CJK terms without punctuation or citations", () => {
  const core = loadWebCore();
  const latin = Array.from(core.tokenizeTextSegment("Large (RAG) [12] pre-trained kernel, 2026."), (t) => t.text);
  assert.deepEqual(latin, ["Large", "RAG", "pre-trained", "kernel"]);

  const cjk = Array.from(core.tokenizeTextSegment("神经网络的注意力机制"), (t) => t.text);
  assert.deepEqual(cjk, ["神经", "网络", "注意", "力机制"]);
  assert.ok(cjk.every((t) => !t.includes("的")));
});

test("website hit-testing keeps words tight, maps under-word strip to enclosing sentence, and leaves inter-word gaps empty", () => {
  const core = loadWebCore();
  const sentences = core.splitSentencesWithSpans(
    "See Fig. 2 (e.g. lr=0.01) for radial kernel. Spaces separate linear boundaries.",
  );
  assert.equal(sentences.length, 2);
  assert.equal(sentences[0].text, "See Fig. 2 (e.g. lr=0.01) for radial kernel.");
  assert.equal(sentences[1].text, "Spaces separate linear boundaries.");

  const semicolonSents = core.splitSentencesWithSpans(
    "I want to shop; I want to sleep;",
  );
  assert.equal(semicolonSents.length, 2);
  assert.equal(semicolonSents[0].text, "I want to shop");
  assert.equal(semicolonSents[1].text, "I want to sleep");

  const cjkSemicolonSents = core.splitSentencesWithSpans("我想购物；我想睡觉；");
  assert.equal(cjkSemicolonSents.length, 2);
  assert.equal(cjkSemicolonSents[0].text, "我想购物");
  assert.equal(cjkSemicolonSents[1].text, "我想睡觉");

  const words = [
    // Line 1 (y = 120..138): Sentence 0
    { word: "radial", left: 110, top: 120, right: 165, bottom: 138, width: 55, height: 18 },
    { word: "kernel", left: 175, top: 120, right: 230, bottom: 138, width: 55, height: 18 },
    // Line 2 (y = 150..168 — 12px below line 1): Sentence 1
    { word: "Spaces", left: 110, top: 150, right: 165, bottom: 168, width: 55, height: 18 },
    { word: "separate", left: 175, top: 150, right: 245, bottom: 168, width: 70, height: 18 },
  ];
  const lineBands = core.computeLineBands(words);
  const entry = core.annotateEntrySentences({
    text: "radial kernel. Spaces separate.",
    prevText: "",
    nextText: "",
    rect: { left: 100, top: 100, right: 400, bottom: 184, width: 300, height: 84 },
    lineBands,
    words,
  });
  const entries = [entry];

  // Word boxes stay tight (NOT extended downward into inter-line gap).
  assert.equal(words[0].bottom, 138);
  assert.equal(words[1].bottom, 138);
  assert.equal(words[0].sentenceZone.top, 138);
  assert.equal(words[0].sentenceZone.bottom, 150);

  // Inside word box -> word mode
  const wordHit = core.hitTestHotzones(200, 128, entries);
  assert.equal(wordHit?.mode, "word");
  assert.equal(wordHit?.word, "kernel");

  // Directly below "kernel" in the inter-line strip -> sentence mode for Sentence 0!
  const underWordSent0 = core.hitTestHotzones(200, 144, entries);
  assert.equal(underWordSent0?.mode, "sentence");
  assert.equal(underWordSent0?.word, "kernel");
  assert.equal(underWordSent0?.sentenceText, "radial kernel.");
  assert.equal(underWordSent0?.sentenceIndex, 0);

  // Directly below "Spaces" on the final line -> sentence mode for Sentence 1!
  const underWordSent1 = core.hitTestHotzones(130, 172, entries);
  assert.equal(underWordSent1?.mode, "sentence");
  assert.equal(underWordSent1?.word, "Spaces");
  assert.equal(underWordSent1?.sentenceText, "Spaces separate.");
  assert.equal(underWordSent1?.sentenceIndex, 1);

  // Between two adjacent words on the same line (x = 170, y = 128) -> NO hotzone (null)
  const interWordGapHit = core.hitTestHotzones(170, 128, entries);
  assert.equal(interWordGapHit, null);

  // Inter-word vertical gap inside the inter-line band (x = 170, y = 144) -> NO hotzone (null)
  const interWordBelowGapHit = core.hitTestHotzones(170, 144, entries);
  assert.equal(interWordBelowGapHit, null);

  // On top edge -> paragraph mode
  const edgeHit = core.hitTestHotzones(250, 98, entries);
  assert.equal(edgeHit?.mode, "paragraph");

  // Trailing blank area to the right of Line 2's last word (x = 320, y = 158) -> paragraph mode
  const trailingBlankHit = core.hitTestHotzones(320, 158, entries);
  assert.equal(trailingBlankHit?.mode, "paragraph");

  // Below the final line's sentence strip inside paragraph bottom edge (x = 140, y = 186) -> paragraph mode
  const bottomEdgeHit = core.hitTestHotzones(140, 186, entries);
  assert.equal(bottomEdgeHit?.mode, "paragraph");

  // Completely outside paragraph box -> null
  const outsideHit = core.hitTestHotzones(40, 40, entries);
  assert.equal(outsideHit, null);

  // Sticky outer margin keeps tracking previous word and sentence across inter-word white gaps.
  const radialHit = core.hitTestHotzones(130, 128, entries);
  assert.equal(radialHit?.word, "radial");
  assert.equal(core.isWithinStickyMargin(170, 128, radialHit), true);
  assert.equal(core.isWithinStickyMargin(170, 180, radialHit), false);
  assert.equal(core.isWithinStickyMargin(170, 144, underWordSent0), true);

  // Paragraph sticky outer margin extends slightly outside the outer paragraph border.
  assert.equal(core.isWithinStickyMargin(250, 82, edgeHit), true);
  assert.equal(core.isWithinStickyMargin(250, 40, edgeHit), false);
});

test("ePDF spatial clustering separates two columns, rejoins split fragments, and de-hyphenates wraps", () => {
  const core = loadWebCore();
  const rawWords = [
    // Title spanning top (larger font height = 22px)
    { word: "Interactive", left: 60, top: 30, right: 170, bottom: 52, width: 110, height: 22, hadTrailingSpace: true },
    { word: "Reading", left: 178, top: 30, right: 265, bottom: 52, width: 87, height: 22, hadTrailingSpace: false },

    // Left column, line 1 (y = 80..94) with kerning-split "trans"+"former" and trailing hyphen "knowl-"
    { word: "trans", left: 60, top: 80, right: 90, bottom: 94, width: 30, height: 14, hadTrailingSpace: false },
    { word: "former", left: 90.5, top: 80, right: 130, bottom: 94, width: 39.5, height: 14, hadTrailingSpace: true },
    { word: "knowl-", left: 136, top: 80, right: 180, bottom: 94, width: 44, height: 14, trailingHyphen: true, hadTrailingSpace: false },

    // Left column, line 2 (y = 98..112) completing "edge."
    { word: "edge", left: 60, top: 98, right: 92, bottom: 112, width: 32, height: 14, trailingPunct: ".", hadTrailingSpace: true },
    { word: "works", left: 98, top: 98, right: 138, bottom: 112, width: 40, height: 14, trailingPunct: ".", hadTrailingSpace: false },

    // Right column, line 1 (same y = 80..94, across a 100px column gutter!)
    { word: "Kernel", left: 280, top: 80, right: 325, bottom: 94, width: 45, height: 14, hadTrailingSpace: true },
    { word: "methods", left: 332, top: 80, right: 390, bottom: 94, width: 58, height: 14, hadTrailingSpace: false },

    // Right column, line 2 (y = 98..112)
    { word: "scale", left: 280, top: 98, right: 316, bottom: 112, width: 36, height: 14, hadTrailingSpace: true },
    { word: "well", left: 322, top: 98, right: 350, bottom: 112, width: 28, height: 14, trailingPunct: ".", hadTrailingSpace: false },
  ];

  const paragraphs = core.clusterPdfWordsIntoParagraphs(rawWords);
  assert.equal(paragraphs.length, 3);

  // Title detected as heading
  assert.equal(paragraphs[0].isHeading, true);
  assert.equal(paragraphs[0].text, "Interactive Reading");

  // Left column stays separate from right column, merges "transformer", and de-hyphenates "knowledge"
  assert.equal(paragraphs[1].text, "transformer knowledge. works.");
  const leftWords = Array.from(paragraphs[1].words, (w) => w.word);
  assert.ok(leftWords.includes("transformer"));
  assert.equal(leftWords.filter((w) => w === "knowledge").length, 2);

  // Right column stays its own clean paragraph
  assert.equal(paragraphs[2].text, "Kernel methods scale well.");
});

test("website overlay uses 50% opacity blue hotzones, hug-text bubble, larger heading font, instant word lookup, and 0.5s sentence/paragraph dwell", () => {
  const core = loadWebCore();
  assert.equal(core.WORD_HOVER_DWELL_MS, 0);
  assert.equal(core.HOVER_DWELL_MS, 500);
  assert.match(contentSource, /--hotzone-blue-50:\s*rgba\(59,\s*130,\s*246,\s*0\.5\)/);
  assert.match(contentSource, /--hotzone-edge-blue-50:\s*rgba\(37,\s*99,\s*235,\s*0\.5\)/);
  assert.match(contentSource, /\.fp-bubble \{[\s\S]*?width:\s*fit-content;/);
  assert.match(contentSource, /@keyframes fp-loading-indicator-morph/);
  assert.match(contentSource, /class="fp-loading-shape"/);
  assert.match(contentSource, /\[data-block-kind="heading"\]/);
  assert.doesNotMatch(contentSource, /\$\{.*word.*\}\s*→/);
  assert.match(backgroundSource, /\/web\/translations/);
  assert.match(backgroundSource, /\/web\/ocr/);
  assert.match(backgroundSource, /ocr-web-image/);
  assert.match(backgroundSource, /toggle-web-image-ocr/);
  assert.match(backgroundSource, /captureVisibleTab/);
  assert.match(backgroundSource, /fusionpdf-web-translate/);
  assert.match(backgroundSource, /toggle-web-hotzones/);
  assert.match(backgroundSource, /type:\s*"checkbox"/);
  assert.match(backgroundSource, /fusionpdf\.webShowHotzones/);
  assert.match(backgroundSource, /fusionpdf\.webImageOcr/);
  assert.match(popupHtml, /id="imageOcrSwitch"/);
  assert.doesNotMatch(popupHtml, /<script(?![^>]*\bsrc=)/i);
  assert.doesNotMatch(popupHtml, /\son[a-z]+=/i);
});

test("buildOcrEntriesForRect maps OCR word boxes to viewport hotzones", () => {
  const core = loadWebCore();
  const ocrWords = [
    { text: "Visual", bbox: [40, 40, 120, 70] },
    { text: "abstract.", bbox: [130, 40, 240, 70] },
    { text: "Second", bbox: [40, 90, 130, 120] },
    { text: "line.", bbox: [140, 90, 200, 120] },
  ];
  const entries = core.buildOcrEntriesForRect(
    ocrWords,
    400,
    200,
    { left: 100, top: 200, right: 300, bottom: 300, width: 200, height: 100 },
  );
  assert.equal(entries.length, 1);
  assert.equal(entries[0].text, "Visual abstract. Second line.");
  assert.equal(entries[0].words.length, 4);

  // First word "Visual" mapped to x=[120..160], y=[220..235]
  const wordHit = core.hitTestHotzones(140, 227, entries);
  assert.equal(wordHit?.mode, "word");
  assert.equal(wordHit?.word, "Visual");

  // Under-word strip between line 1 (235) and line 2 (245) -> sentence mode
  const sentHit = core.hitTestHotzones(140, 240, entries);
  assert.equal(sentHit?.mode, "sentence");
  assert.equal(sentHit?.sentenceText, "Visual abstract.");
});

test("buildOcrEntriesForRect preserves verbatim OCR lines with CJK particles and hyphenated terms", () => {
  const core = loadWebCore();
  const ocrWords = [
    { text: "FusionPDF", bbox: [20, 20, 100, 44] },
    { text: "使用", bbox: [104, 20, 140, 44] },
    { text: "RapidOCR", bbox: [144, 20, 220, 44] },
    { text: "ONNX", bbox: [236, 20, 285, 44] },
    { text: "Hy-", bbox: [320, 20, 360, 44] },
    { text: "MT3-1.8B", bbox: [20, 52, 110, 76] },
    { text: "模型", bbox: [114, 52, 150, 76] },
    { text: "生成译文", bbox: [154, 52, 220, 76] },
  ];
  const ocrLines = [
    { text: "FusionPDF使用RapidOCR与ONNX在本地提取，再交由Hy-", bbox: [20, 20, 360, 44] },
    { text: "MT3-1.8B模型生成译文。", bbox: [20, 52, 230, 76] },
  ];
  const entries = core.buildOcrEntriesForRect(
    ocrWords,
    400,
    100,
    { left: 0, top: 0, right: 400, bottom: 100, width: 400, height: 100 },
    null,
    ocrLines,
  );
  assert.equal(entries.length, 1);
  assert.equal(
    entries[0].text,
    "FusionPDF使用RapidOCR与ONNX在本地提取，再交由Hy-MT3-1.8B模型生成译文。",
  );
  assert.ok(entries[0].text.includes("与"));
  assert.ok(entries[0].text.includes("在"));
  assert.ok(entries[0].text.includes("Hy-MT3-1.8B"));
});
