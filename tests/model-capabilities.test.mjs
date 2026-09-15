import assert from "node:assert/strict";
import test from "node:test";

import {
  getReasoningControlState,
  normalizeModelCapabilities,
  shouldShowReasoningSuggestion,
} from "../model-capabilities.js";

test("missing model capabilities are treated as unsupported", () => {
  const capabilities = normalizeModelCapabilities();
  assert.deepEqual(capabilities, {
    supportsReasoning: false,
    supportsReasoningEffort: false,
    reasoningEffortValues: ["low"],
  });
});

test("reasoning effort values are normalized and gated by support", () => {
  const capabilities = normalizeModelCapabilities({
    supports_reasoning: true,
    supports_reasoning_effort: true,
    reasoning_effort_values: ["low", "max", "invalid"],
  });

  assert.deepEqual(capabilities, {
    supportsReasoning: true,
    supportsReasoningEffort: true,
    reasoningEffortValues: ["low", "max"],
  });
  assert.deepEqual(getReasoningControlState(capabilities, false), {
    reasoningUnsupported: false,
    effortUnsupported: false,
    effortDisabled: true,
    effortValues: ["low", "max"],
  });
  assert.equal(
    shouldShowReasoningSuggestion(capabilities, {
      reasoningTouched: false,
      reasoningHintSeen: false,
    }),
    true,
  );
  assert.equal(
    shouldShowReasoningSuggestion(capabilities, {
      reasoningTouched: false,
      reasoningHintSeen: true,
    }),
    false,
  );
});
