export function fallbackText(value, fallback = 'Not reported by this run') {
  if (typeof value === 'string') {
    return value.trim() ? value : fallback;
  }
  if (value === null || value === undefined) {
    return fallback;
  }
  return String(value);
}

export function formatMetricValue(value, digits = 3) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : 'Not computed';
}

export function formatLatency(value) {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)}s` : 'Not reported by this run';
}

export function formatTokenUsage(usage = null, unavailableReason = '') {
  if (usage && Number.isFinite(usage.total_tokens)) {
    return `${usage.total_tokens} tokens`;
  }
  return unavailableReason || 'Token usage was not reported by this run';
}

export function describeValidator(validator = {}) {
  const warnings = Array.isArray(validator.non_blocking_warnings) ? validator.non_blocking_warnings : [];
  if (validator.approved && warnings.length) {
    return 'Approved with warnings';
  }
  return validator.approved ? 'Approved' : 'Blocked';
}

export function describeAnswerValidation(metadata = {}) {
  const attemptCount = Number.isFinite(metadata.llm_attempt_count) ? metadata.llm_attempt_count : 0;
  const sourceLabels = {
    llm_validated: 'Validated local LLM answer',
    llm_failed_validation: 'LLM answer could not be safely validated',
    key_missing: 'LLM provider key missing',
    provider_timeout: 'LLM provider timed out',
    provider_http_error: 'LLM provider HTTP error',
    provider_network_error: 'LLM provider network error',
    provider_unexpected_error: 'LLM provider unexpected error',
    provider_unavailable: 'LLM provider unavailable',
    workflow_not_ready: 'Workflow needs clarification',
  };
  const validationLabels = {
    llm_draft_accepted: 'LLM draft accepted',
    llm_failed_validation: 'LLM answer failed validation',
    key_missing: 'LLM provider key missing',
    provider_timeout: 'LLM provider timed out',
    provider_http_error: 'LLM provider HTTP error',
    provider_network_error: 'LLM provider network error',
    provider_unexpected_error: 'LLM provider unexpected error',
    provider_unavailable: 'LLM provider unavailable',
    workflow_not_ready: 'Workflow needs clarification',
  };
  let validationLabel = validationLabels[metadata.answer_validation_status] ?? 'Not reported by this run';
  if (metadata.answer_validation_status === 'llm_repair_loop_accepted') {
    validationLabel = `LLM repair loop accepted after ${attemptCount} attempts`;
  }
  return {
    sourceLabel: sourceLabels[metadata.final_answer_source] ?? 'Not reported by this run',
    validationLabel,
    attemptLabel: String(attemptCount),
  };
}

export function describeExecution(execution = {}) {
  const statusLabel = execution.mode === 'executed_regression' ? 'Executed regression comparison' : 'Recommendation only';
  return {
    statusLabel,
    selectedModelLabel: fallbackText(execution.selected_executor_model, 'Not selected in this run'),
    metricsAvailable: Boolean(execution.metrics_available),
    metricsMessage: execution.metrics_available ? null : 'Predictive metrics: Not computed in this run',
    metricsReason:
      execution.metrics_reason ?? 'This run did not return executable regression-comparison metrics.',
  };
}
