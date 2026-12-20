import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html = readFileSync(new URL("../reader.html", import.meta.url), "utf8");
const css = readFileSync(new URL("../styles.css", import.meta.url), "utf8");
const app = readFileSync(new URL("../app.js", import.meta.url), "utf8");

test("formula switch is permanently disabled", () => {
  const formula = html.match(/<button[\s\S]*?id="formulaSwitch"[\s\S]*?<\/button>/)?.[0] || "";
  assert.match(formula, /aria-checked="false"/);
  assert.match(formula, /\sdisabled(?:\s|>)/);
  assert.match(html, />Enable formula \(not yet\)</);
});

test("remember control follows model input and keeps accessible label", () => {
  const modelIndex = html.indexOf('id="modelInput"');
  const rememberIndex = html.indexOf('id="rememberApiKeySwitch"');
  assert.ok(modelIndex >= 0);
  assert.ok(rememberIndex > modelIndex);
  assert.match(html, />Remember</);
  assert.match(html, /aria-label="Remember API key"/);
});

test("translation bubble uses compact text with preserved line breaks", () => {
  const bubble = css.match(/\.translation-bubble \{([\s\S]*?)\}/)?.[1] || "";
  const block = css.match(/\.translation-bubble p \{([\s\S]*?)\}/)?.[1] || "";
  assert.match(bubble, /padding:\s*18px 24px 12px/);
  assert.match(block, /font-size:\s*var\(--translation-bubble-font-size\)/);
  assert.match(block, /line-height:\s*var\(--translation-bubble-line-height\)/);
  assert.match(block, /white-space:\s*pre-wrap/);
  assert.match(css, /--translation-bubble-font-size:\s*12px/);
  assert.match(css, /--translation-bubble-line-height:\s*18px/);
});

test("settings expose the supported translation font sizes", () => {
  for (const size of [12, 14, 16, 18]) {
    assert.match(html, new RegExp(`<option value="${size}">${size}px</option>`));
  }
});

test("translatable regions use the default cursor", () => {
  const block = css.match(/\.ocr-area \{([\s\S]*?)\}/)?.[1] || "";
  assert.match(block, /cursor:\s*default/);
});

test("welcome copy states FusionPDF does not take over default PDF handling", () => {
  assert.match(
    html,
    /Chrome keeps your default PDF opening behavior\. FusionPDF only opens PDFs you explicitly choose\./,
  );
});

test("advanced settings expose reasoning controls with unsupported defaults", () => {
  assert.match(html, />Advanced Settings</);
  assert.match(html, /id="reasoningSwitch"/);
  assert.match(html, /aria-disabled="true"/);
  assert.match(html, /id="thinkingEffortSelect"/);
  for (const effort of ["low", "high", "max"]) {
    assert.match(html, new RegExp(`<option value="${effort}">`));
  }
  assert.match(
    html,
    /Open Advanced Settings to enable reasoning for better accuracy, but slower translation\./,
  );
});

test("provider construction and capability updates share the app integration path", () => {
  assert.match(app, /buildProviderRequestConfig\(\{/);
  assert.match(app, /capabilities:\s*modelCapabilities/);
  assert.match(app, /advancedSettings/);
  assert.match(app, /applyModelCapabilities\(result\)/);
  assert.ok((app.match(/translationCache\.clear\(\)/g) || []).length >= 3);
});

test("hover translation hotzones render in 50% opacity blue and separate paragraph vs word modes", () => {
  assert.match(css, /--hotzone-blue-50:\s*rgba\(59,\s*130,\s*246,\s*0\.5\)/);
  assert.match(css, /--hotzone-edge-blue-50:\s*rgba\(37,\s*99,\s*235,\s*0\.5\)/);
  assert.match(css, /\.ocr-paragraph-hotzone/);
  assert.match(css, /\.ocr-word-hotzone/);
  assert.match(app, /paraBtn\.dataset\.hoverMode\s*=\s*"paragraph"/);
  assert.match(app, /wordBtn\.dataset\.hoverMode\s*=\s*"word"/);
  assert.match(app, /api\.locateInteractiveBlocks/);
  assert.match(app, /api\.translateContextual/);
  assert.doesNotMatch(app, /\$\{word\}\s*→\s*\$\{translatedText\}/);
});
