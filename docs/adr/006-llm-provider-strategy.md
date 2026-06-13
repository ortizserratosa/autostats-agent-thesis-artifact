# ADR-006: LLM Provider Strategy

## Status

Accepted

## Context

The project must integrate AI in the workflow while preserving deterministic offline execution and preventing LLMs from approving unsupported recommendations. LLMs are useful for summarization, report drafting, and secondary critique, but they are also a source of hallucination and reproducibility risk.

## Alternatives Considered

### Option A: No LLM

Pros:

- Fully deterministic and offline.
- Lower operational complexity.
- No API-key or provider availability issues.

Cons:

- Does not demonstrate LLM-assisted agent workflows.
- Less aligned with the thesis topic.
- Misses the opportunity to study hallucination mitigation.

### Option B: Local Ollama Model `gem3-12`

Pros:

- Local experimentation without paid API calls.
- Useful for low-cost draft mode.
- Keeps sensitive data local if the model is available.

Cons:

- Quality and context length may be lower than hosted frontier models.
- Requires local Ollama setup.
- Model availability is environment-dependent.

### Option C: Gemini API

Pros:

- Useful for long-context synthesis and documentation extraction.
- Hosted model availability can simplify large-context experiments.
- Good candidate for comparing long-context retrieval-plus-generation.
- Supports a configured fallback model for transient quota, service, timeout, or network failures.

Cons:

- Requires API key and network access.
- External service dependency.
- Must record model and prompt metadata for reproducibility.
- Must avoid retrying malformed requests or missing-key failures as if they were availability problems.

### Option D: Anthropic API

Pros:

- Strong candidate for critical review and high-quality report drafting.
- Useful for adversarial methodological critique.
- Good fit for comparing LLM review against deterministic Validator rules.

Cons:

- Requires API key and network access.
- Paid or quota-limited use.
- Cannot be allowed to override deterministic validation.

### Option E: Multi-Provider Abstraction

Pros:

- Allows deterministic mode, Ollama, Gemini, and Anthropic behind a common interface.
- Makes provider comparison possible in thesis experiments.
- Isolates secret handling and provider-specific APIs.

Cons:

- More code than a single-provider implementation.
- Requires consistent metadata capture.
- Provider-specific failure modes still need graceful handling.

## Decision

Use deterministic mode as the default. Integrate LLMs as optional summarizer, reviewer, and writer components behind a common `LLMClient` interface. Use Ollama for local experimentation, Gemini for long-context extraction or synthesis, and Anthropic for critical review and report drafting. The deterministic Validator retains final authority.

Each LLM-assisted run writes provider/model-aware artifacts rather than generic filenames. Gemini records `requested_model`, `used_model`, `fallback_model`, `fallback_used`, `fallback_reason`, and `candidate_count`; it retries `GEMINI_FALLBACK_MODEL` only for transient HTTP 429/503, timeout, or network failures.

## Rationale

This strategy supports the thesis topic while keeping the MVP reliable. LLMs can help generate readable reports and secondary critiques, but their outputs are always recorded with provider, model, prompt template, retrieved source IDs, and Validator status. Environment variables are used for configuration; no secrets are hardcoded.

## Consequences

The project can run offline in deterministic mode and can optionally run LLM-assisted demos where providers are available. Missing API keys or unavailable local models must fail gracefully and write deterministic fallback metadata. Provider-specific artifacts make side-by-side comparisons reproducible. Future work should evaluate LLM-generated drafts for unsupported claims and citation faithfulness.

## Relation to RAG + Agents Thesis

This decision makes LLM limitations and mitigation mechanisms explicit. RAG constrains the evidence context, agents separate drafting from validation, and the Validator prevents LLM outputs from becoming final authority.

## Validation or Evidence

- `src/autostats_agent/llm/base.py`
- `src/autostats_agent/llm/ollama_client.py`
- `src/autostats_agent/llm/gemini_client.py`
- `src/autostats_agent/llm/anthropic_client.py`
- `src/autostats_agent/agents/scientific_writer.py`
- `tests/test_llm_metadata.py`
- `scripts/demo_llm_assisted.py --provider anthropic --skip-workflow` writes deterministic fallback metadata when `ANTHROPIC_API_KEY` is missing.
- `scripts/demo_llm_provider_comparison.py` writes `reports/llm_provider_comparison.json` and `reports/llm_provider_comparison.md`.
- Gemini tests cover transient fallback and no-fallback malformed-request behavior.
