import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const manifest = JSON.parse(
  readFileSync(new URL("../manifest.json", import.meta.url), "utf8"),
);

test("manifest uses only the narrow context menu permission", () => {
  assert.deepEqual(manifest.permissions, ["storage", "contextMenus"]);
  assert.equal(manifest.host_permissions.includes("<all_urls>"), false);
  assert.equal(manifest.permissions.includes("tabs"), false);
  assert.equal(manifest.permissions.includes("webRequest"), false);
  assert.equal(manifest.permissions.includes("declarativeNetRequest"), false);
});
