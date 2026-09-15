export const REASONING_EFFORT_VALUES = ["low", "high", "max"];

export function buildProviderRequestConfig({
  baseUrl = "",
  apiKey = "",
  model = "",
  capabilities = {},
  advancedSettings = {},
} = {}) {
  if (!baseUrl && !apiKey && !model) {
    return null;
  }

  const provider = {
    ...(baseUrl ? { base_url: baseUrl } : {}),
    ...(apiKey ? { api_key: apiKey } : {}),
    ...(model ? { model } : {}),
  };

  if (capabilities.supportsReasoning === true) {
    provider.reasoning_enabled = advancedSettings.reasoningEnabled === true;
  }

  if (capabilities.supportsReasoningEffort === true) {
    provider.reasoning_effort = REASONING_EFFORT_VALUES.includes(
      advancedSettings.thinkingEffort,
    )
      ? advancedSettings.thinkingEffort
      : "low";
  }

  return provider;
}

export function buildProviderCacheSignature(provider) {
  if (!provider) {
    return "server-default";
  }

  const reasoningState =
    provider.reasoning_enabled === undefined
      ? "reasoning-unsupported"
      : `reasoning-${provider.reasoning_enabled}`;
  const effortState =
    provider.reasoning_effort === undefined
      ? "effort-unsupported"
      : `effort-${provider.reasoning_effort}`;

  return [
    provider.base_url || "server-url",
    provider.model || "server-model",
    provider.api_key ? "custom-key" : "server-key",
    reasoningState,
    effortState,
  ].join("|");
}
