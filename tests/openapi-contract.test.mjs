import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

const contract = readFileSync(
  new URL("../contracts/openapi.yaml", import.meta.url),
);
const yaml = contract.toString("utf8");

test("contract exactly matches the backend frozen OpenAPI revision", () => {
  const hash = createHash("sha256").update(contract).digest("hex");
  assert.equal(
    hash,
    "5f2540bfad4d1ef9a51cb01bb0d9aa3d8f149d883f62967d33978502efcba49d",
  );
});

test("ProviderConfig includes reasoning controls", () => {
  const block =
    yaml.match(/\n    ProviderConfig:\n([\s\S]*?)\n    TranslationRequest:/)?.[1] || "";
  assert.match(block, /\n        reasoning_enabled:/);
  assert.match(block, /\n        reasoning_effort:/);
});

test("ProviderTestResponse requires model reasoning capabilities", () => {
  const block =
    yaml.match(/\n    ProviderTestResponse:\n([\s\S]*?)\n    ErrorResponse:/)?.[1] || "";
  assert.match(block, /supports_reasoning/);
  assert.match(block, /supports_reasoning_effort/);
  assert.match(block, /reasoning_effort_values/);

  const requiredMatch = block.match(/required:\n        \[([^\]]+)\]/);
  assert.ok(requiredMatch);
  const required = requiredMatch[1].split(",").map((value) => value.trim());
  assert.ok(required.includes("supports_reasoning"));
  assert.ok(required.includes("supports_reasoning_effort"));
  assert.ok(required.includes("reasoning_effort_values"));
});

test("ErrorResponse includes provider output failure codes", () => {
  assert.match(yaml, /provider_output_truncated/);
  assert.match(yaml, /provider_empty_content/);
  assert.match(yaml, /provider_invalid_response/);
});
