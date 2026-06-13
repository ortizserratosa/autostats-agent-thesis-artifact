# End-to-End Workflow Matrix

Generated at: `2026-05-26T20:35:03`.
Default Ollama model: `gemma3:12b`.
Default advisor model: `deepseek-r1:32b`.
Default writer model: `gemma3:12b`.
Anthropic available: `False`.
Provider timeout seconds: `None`.
Rows completed: `6` / `6`.

## Summary Table

| Dataset | Config | Provider | Retrieval | Workflow | Provider status | Executor | Advisor | Intent | RMSE | R2 | Coverage | Width | Answer | Latency |
|---|---|---|---|---|---|---:|---|---|---:|---:|---:|---:|---|---:|
| clean_energy | A_chroma_ollama | ollama | chroma | completed | provider_success | ridge | ridge | ModelComparison-Stats-Diagnostics | 23.048 | 0.948 | 0.972 | 98.368 | llm_validated | 260.435 |
| clean_energy | C_jsonl_ollama | ollama | jsonl_lexical | completed | provider_success | ridge | ridge | ModelComparison-Stats-Diagnostics | 23.048 | 0.948 | 0.972 | 98.368 | llm_validated | 252.355 |
| nonlinear_claims | A_chroma_ollama | ollama | chroma | completed | provider_success | hist_gradient_boosting | hist_gradient_boosting | general | 264.678 | 0.810 | 0.953 | 917.322 | llm_validated | 260.061 |
| nonlinear_claims | C_jsonl_ollama | ollama | jsonl_lexical | completed | provider_success | hist_gradient_boosting | hist_gradient_boosting | general | 264.678 | 0.810 | 0.953 | 917.322 | llm_validated | 230.391 |
| messy_education | A_chroma_ollama | ollama | chroma | completed | provider_success | ridge | regularized_linear_models | Uncertainty-focused prediction | 5.848 | 0.675 | 0.958 | 21.818 | llm_validated | 273.551 |
| messy_education | C_jsonl_ollama | ollama | jsonl_lexical | completed | provider_success | ridge | regularized_linear_models | Uncertainty-focused prediction | 5.848 | 0.675 | 0.958 | 21.818 | llm_validated | 269.099 |

## Provider And Backend Findings

Validated LLM answers: 6 / 6 completed rows. Provider-success rows: 6. Key-missing rows: 0. Timeout rows: 0. HTTP-error rows: 0. Network-error rows: 0. Unexpected-provider-error rows: 0. Retrieval fallback rows: 0. Latency and answer quality should be interpreted per dataset because executor fitting dominates some cells while provider calls dominate others.

## Failure Modes

- No matrix-level failure modes were recorded.

## Recommendation

- Product path: Chroma retrieval plus Ollama `gemma3:12b` when local Ollama is available.
- Fallback path: JSONL lexical retrieval for retrieval reliability; deterministic final prose remains test/internal only.
- Hosted comparison: Anthropic rows now report key-missing, timeout, HTTP, network, and unexpected provider failures separately from workflow execution so provider issues do not look like statistical workflow failures.
