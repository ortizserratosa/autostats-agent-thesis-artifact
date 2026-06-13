# End-to-End Workflow Matrix

Generated at: `2026-05-21T13:04:24`.
Default Ollama model: `gemma3:12b`.
Anthropic available: `True`.
Provider timeout seconds: `60.0`.
Rows completed: `12` / `12`.

## Summary Table

| Dataset | Config | Provider | Retrieval | Workflow | Provider status | Executor | Advisor family | RMSE | R2 | Coverage | Width | Answer | Latency |
|---|---|---|---|---|---|---:|---|---:|---:|---:|---:|---|---:|
| clean_energy | A_chroma_ollama | ollama | chroma | completed | provider_success | ridge | regularized_linear_models | 23.048 | 0.948 | 0.972 | 98.368 | llm_validated | 51.086 |
| clean_energy | B_chroma_anthropic | anthropic | chroma | completed | provider_success | ridge | regularized_linear_models | 23.048 | 0.948 | 0.972 | 98.368 | llm_validated | 30.218 |
| clean_energy | C_jsonl_ollama | ollama | jsonl_lexical | completed | provider_success | ridge | regularized_linear_models | 23.048 | 0.948 | 0.972 | 98.368 | llm_validated | 48.821 |
| clean_energy | D_jsonl_anthropic | anthropic | jsonl_lexical | completed | provider_success | ridge | regularized_linear_models | 23.048 | 0.948 | 0.972 | 98.368 | llm_validated | 30.693 |
| nonlinear_claims | A_chroma_ollama | ollama | chroma | completed | provider_success | hist_gradient_boosting | regularized_linear_models | 264.678 | 0.810 | 0.953 | 917.322 | llm_validated | 48.976 |
| nonlinear_claims | B_chroma_anthropic | anthropic | chroma | completed | provider_success | hist_gradient_boosting | regularized_linear_models | 264.678 | 0.810 | 0.953 | 917.322 | llm_validated | 35.109 |
| nonlinear_claims | C_jsonl_ollama | ollama | jsonl_lexical | completed | provider_success | hist_gradient_boosting | regularized_linear_models | 264.678 | 0.810 | 0.953 | 917.322 | llm_validated | 55.203 |
| nonlinear_claims | D_jsonl_anthropic | anthropic | jsonl_lexical | completed | provider_success | hist_gradient_boosting | regularized_linear_models | 264.678 | 0.810 | 0.953 | 917.322 | llm_validated | 30.790 |
| messy_education | A_chroma_ollama | ollama | chroma | completed | provider_success | ridge | regularized_linear_models | 5.848 | 0.675 | 0.958 | 21.818 | llm_validated | 73.069 |
| messy_education | B_chroma_anthropic | anthropic | chroma | completed | provider_success | ridge | regularized_linear_models | 5.848 | 0.675 | 0.958 | 21.818 | llm_validated | 30.866 |
| messy_education | C_jsonl_ollama | ollama | jsonl_lexical | completed | provider_success | ridge | regularized_linear_models | 5.848 | 0.675 | 0.958 | 21.818 | llm_validated | 53.067 |
| messy_education | D_jsonl_anthropic | anthropic | jsonl_lexical | completed | provider_success | ridge | regularized_linear_models | 5.848 | 0.675 | 0.958 | 21.818 | llm_validated | 30.431 |

## Provider And Backend Findings

Validated LLM answers: 12 / 12 completed rows. Provider-success rows: 12. Key-missing rows: 0. Timeout rows: 0. HTTP-error rows: 0. Network-error rows: 0. Unexpected-provider-error rows: 0. Retrieval fallback rows: 0. Latency and answer quality should be interpreted per dataset because executor fitting dominates some cells while provider calls dominate others.

## Failure Modes

- No matrix-level failure modes were recorded.

## Recommendation

- Product path: Chroma retrieval plus Ollama `gemma3:12b` when local Ollama is available.
- Fallback path: JSONL lexical retrieval for retrieval reliability; deterministic final prose remains test/internal only.
- Hosted comparison: Anthropic rows now report key-missing, timeout, HTTP, network, and unexpected provider failures separately from workflow execution so provider issues do not look like statistical workflow failures.
