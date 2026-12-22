import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";

const manifest = JSON.parse(
  readFileSync(new URL("../manifest.json", import.meta.url), "utf8"),
);

test("manifest uses only narrow storage, contextMenus, and activeTab permissions", () => {
  assert.deepEqual(manifest.permissions, ["storage", "contextMenus", "activeTab"]);
  assert.equal(manifest.host_permissions.includes("<all_urls>"), false);
  assert.equal(manifest.permissions.includes("tabs"), false);
  assert.equal(manifest.permissions.includes("webRequest"), false);
  assert.equal(manifest.permissions.includes("declarativeNetRequest"), false);
});

test("manifest registers website content script, popup, and existing icon files", () => {
  assert.equal(manifest.manifest_version, 3);
  assert.equal(manifest.action.default_popup, "popup.html");
  assert.ok(Array.isArray(manifest.content_scripts) && manifest.content_scripts.length === 1);
  assert.deepEqual(manifest.content_scripts[0].matches, ["http://*/*", "https://*/*"]);
  assert.deepEqual(manifest.content_scripts[0].js, ["content/web-translator.js"]);
  assert.equal(manifest.content_scripts[0].run_at, "document_idle");
  assert.equal(manifest.content_scripts[0].all_frames, true);
  assert.equal(manifest.content_scripts[0].match_about_blank, true);

  for (const iconPath of Object.values(manifest.icons)) {
    assert.equal(existsSync(new URL(`../${iconPath}`, import.meta.url)), true);
  }
  assert.equal(existsSync(new URL("../popup.html", import.meta.url)), true);
  assert.equal(existsSync(new URL("../content/web-translator.js", import.meta.url)), true);
});
