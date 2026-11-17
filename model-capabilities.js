export const THINKING_EFFORT_VALUES = ["low", "high", "max"];

export const DEFAULT_MODEL_CAPABILITIES = Object.freeze({
  supportsReasoning: false,
  supportsReasoningEffort: false,
  reasoningEffortValues: ["low"],
});

export function normalizeModelCapabilities(payload = {}) {
  const supportsReasoning = payload.supports_reasoning === true;
  const supportsReasoningEffort =
    supportsReasoning && payload.supports_reasoning_effort === true;
  const supportedValues = Array.isArray(payload.reasoning_effort_values)
    ? payload.reasoning_effort_values.filter((value) =>
        THINKING_EFFORT_VALUES.includes(value),
      )
    : [];

  return {
    supportsReasoning,
    supportsReasoningEffort,
    reasoningEffortValues:
      supportsReasoningEffort && supportedValues.length
        ? supportedValues
        : ["low"],
  };
}

export function getReasoningControlState(capabilities, reasoningEnabled) {
  const supportsReasoning = capabilities?.supportsReasoning === true;
  const supportsEffort =
    supportsReasoning && capabilities?.supportsReasoningEffort === true;

  return {
    reasoningUnsupported: !supportsReasoning,
    effortUnsupported: !supportsEffort,
    effortDisabled: supportsEffort && !reasoningEnabled,
    effortValues:
      supportsEffort && capabilities.reasoningEffortValues.length
        ? capabilities.reasoningEffortValues
        : ["low"],
  };
}

export function shouldShowReasoningSuggestion(
  capabilities,
  settings,
  shownThisSession = false,
) {
  return (
    capabilities?.supportsReasoning === true &&
    settings?.reasoningTouched !== true &&
    shownThisSession !== true
  );
}

export function createReasoningSuggestionSession() {
  let shownThisSession = false;

  return {
    shouldShow(capabilities, settings) {
      return shouldShowReasoningSuggestion(
        capabilities,
        settings,
        shownThisSession,
      );
    },

    markShown() {
      shownThisSession = true;
    },

    get shownThisSession() {
      return shownThisSession;
    },
  };
}
