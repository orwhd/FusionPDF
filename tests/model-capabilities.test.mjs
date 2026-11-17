import assert from "node:assert/strict";
import test from "node:test";

import {
  createReasoningSuggestionSession,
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

test("reasoning suggestion shows once per page session and again after reopen", () => {
  const capabilities = normalizeModelCapabilities({
    supports_reasoning: true,
    supports_reasoning_effort: true,
    reasoning_effort_values: ["low"],
  });
  const settings = { reasoningTouched: false };
  const firstSession = createReasoningSuggestionSession();

  assert.equal(firstSession.shouldShow(capabilities, settings), true);
  firstSession.markShown();
  assert.equal(firstSession.shouldShow(capabilities, settings), false);

  const reopenedSession = createReasoningSuggestionSession();
  assert.equal(reopenedSession.shouldShow(capabilities, settings), true);
  assert.equal(
    reopenedSession.shouldShow(capabilities, { reasoningTouched: true }),
    false,
  );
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
    shouldShowReasoningSuggestion(
      capabilities,
      { reasoningTouched: false },
      false,
    ),
    true,
  );
  assert.equal(
    shouldShowReasoningSuggestion(
      capabilities,
      { reasoningTouched: false },
      true,
    ),
    false,
  );
  assert.equal(
    shouldShowReasoningSuggestion(
      capabilities,
      { reasoningTouched: false },
      false,
    ),
    true,
  );
  assert.equal(
    shouldShowReasoningSuggestion(
      capabilities,
      { reasoningTouched: true },
      false,
    ),
    false,
  );
});
