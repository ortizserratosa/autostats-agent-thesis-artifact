# ADR-014: Model and Software Documentation Corpus

## Status

Accepted

## Context

AutoStats-Agent can already execute a deterministic local regression workflow, but the runtime ModelAdvisor needs broader evidence than the original demo-oriented corpus. Recommendations such as "use regularized regression", "prefer survival-specific models", or "map this workflow to Python and R libraries" require explicit source coverage by model family, software ecosystem, assumptions, diagnostics, and forbidden claims.

This milestone is about source acquisition and coverage inspection. It does not implement full AutoML or a large new runtime architecture.

## Alternatives Considered

### Option A: Implement ModelAdvisor First

Pros:

- Produces a visible runtime feature quickly.
- Forces recommendation-report contracts to stabilize.

Cons:

- Risks recommendations that are not yet grounded in enough source coverage.
- Encourages hardcoded advice before the evidence layer is ready.
- Weakens the thesis claim that RAG improves traceability.

### Option B: Register Broad Metadata Only

Pros:

- Very fast to expand source count.
- Keeps canonical methods visible for future work.

Cons:

- Does not improve passage-grounded retrieval.
- Cannot support strong runtime recommendations.
- Makes source volume look better than evidence quality.

### Option C: Build a Lawful Tiered Documentation Corpus

Pros:

- Adds official/open text for core model families and software ecosystems.
- Preserves provenance and copyright constraints.
- Creates auditable coverage reports for Tier 1 and Tier 2 families.
- Prepares ModelAdvisor without overclaiming runtime capability.

Cons:

- Requires careful URL/source curation.
- Some Tier 2 families remain metadata-only.
- Runtime integration remains a separate milestone.

## Decision

Build a lawful Tier 1 / Tier 2 model and software documentation corpus before implementing ModelAdvisor runtime behavior.

Tier 1 families are core recommendation targets and require text-grounded support across methodology and software where feasible. Tier 2 families are registered for cautious or future recommendations. Source volume is not the final objective; source coverage must serve model-family and software recommendation.

## Rationale

The corpus now maps source IDs to model families, software IDs, objectives, problem types, and recommendation-rule hooks. This lets the ModelAdvisor consume a documented evidence base instead of embedding recommendation knowledge directly in code.

The ingestion layer was also improved so modern official documentation pages are not falsely skipped because of HTML parser edge cases. That materially increases full-text coverage while preserving the copyright policy.

## Consequences

This enables:

- coverage reports for Tier 1 and Tier 2 model families;
- retrieval tests for model/software recommendation queries;
- stronger Python/R software mapping in a future RecommendationReport;
- honest provenance counts from the ingestion report.

This does not enable:

- full AutoML;
- exhaustive RAG over all registered sources;
- strong recommendations for Tier 2 families that remain metadata-only;
- causal, uncertainty, inference, or interpretation claims without Validator approval.

## Relation to RAG + Agents Thesis

The decision strengthens the thesis link between RAG and agentic validation. The Librarian can retrieve broader official/open evidence, the Software Recommender can point to mapped source IDs, and the Validator can distinguish text-grounded, metadata-only, and policy-blocked support.

## Validation or Evidence

- `data/rag_sources/source_registry.yaml`
- `data/model_knowledge/source_to_model_family_map.yaml`
- `data/model_knowledge/README.md`
- `scripts/inspect_model_documentation_coverage.py`
- `reports/model_documentation_coverage.json`
- `reports/model_documentation_coverage.md`
- `reports/ingestion_build_report.json`
- `tests/test_model_documentation_retrieval.py`
- `PYTHONPATH=src .venv/bin/python -m autostats_agent.ingest`
- `.venv/bin/python scripts/inspect_model_documentation_coverage.py`
- `.venv/bin/python -m pytest -q`
