# ADR-002: RAG Source Policy

## Status

Accepted

## Context

AutoStats-Agent needs methodological evidence for statistical and ML recommendations, but many canonical references are copyrighted books. The project must be reproducible, shareable, legally defensible, and honest about whether retrieval is metadata-only or text-grounded.

## Alternatives Considered

### Option A: Ingest Copyrighted Books from Any Available PDF

Pros:

- Large amount of high-quality methodological text.
- May improve retrieval coverage quickly.
- Simple from a purely technical indexing perspective.

Cons:

- Legally problematic and not shareable.
- Not reproducible for thesis review or open evaluation.
- Weakens scientific and institutional defensibility.
- Risks training or retrieval from pirated material.

### Option B: Metadata-Only Canonical References

Pros:

- Keeps seminal sources visible as methodological anchors.
- Avoids unauthorized full-text ingestion.
- Enables source-aware rules without claiming passage-level grounding.

Cons:

- Cannot support passage-level citations.
- Retrieval may find metadata rather than detailed arguments.
- Requires careful report language to avoid overclaiming.

### Option C: Open-Access Papers and Textbooks

Pros:

- Shareable and reproducible.
- Can be ingested as text when license and access permit.
- Stronger evidence for passage-grounded retrieval.

Cons:

- Coverage may be uneven across domains.
- Requires curation and license checks.
- Some seminal sources remain unavailable as full text.

### Option D: Official Software Documentation

Pros:

- Strong implementation evidence.
- Current enough to support Python/R workflow recommendations.
- Often explicitly public and easy to cite.

Cons:

- Documentation is not a substitute for methodological theory.
- APIs and pages can change over time.
- Local snapshots must be curated rather than crawled indiscriminately.

### Option E: User-Provided Lawful Excerpts

Pros:

- Allows focused ingestion of copyrighted or institutional material when the user has rights.
- Supports passage-level retrieval on supplied material.
- Keeps provenance explicit.

Cons:

- Requires user action and provenance discipline.
- May limit reproducibility outside the user's environment.
- Must be labeled separately from open-access ingestion.

## Decision

Use canonical copyrighted books as metadata-only anchors unless lawful excerpts are supplied. Ingest open-access sources, official documentation, and local lawful excerpts when available. Every source must carry an explicit ingestion status such as `metadata_only`, `open_access_pending_ingestion`, `official_docs_pending_ingestion`, `ingested_text`, or `ingested_local_excerpt`.

## Rationale

This policy keeps the project legally and academically defensible. It also creates a useful research distinction between metadata-backed evidence and text-grounded RAG. The thesis can evaluate how recommendations change as the evidence layer evolves from source metadata to passage retrieval without relying on pirated or non-shareable material.

## Consequences

The system currently has improved but still limited passage-grounded retrieval: the latest verified ingestion report includes 125 full-text sources, 19 summary-note sources, and 123 metadata-only sources. Reports must not claim full passage-grounded RAG over the complete registry until source coverage is broader. Future work should prioritize lawful open-access and official documentation snapshots.

## Relation to RAG + Agents Thesis

This decision directly supports the thesis topic by making external knowledge provenance explicit. It also gives the Librarian and Validator concrete metadata for deciding whether evidence is strong enough for a final recommendation.

## Validation or Evidence

- `data/rag_sources/source_registry.yaml` schema version 3.
- `scripts/inspect_sources.py --json` reports 268 sources.
- `reports/ingestion_build_report.json` reports 125 full-text sources and 2344 indexed chunks.
- `scripts/inspect_sources.py --policy-check` summarizes allowed versus metadata-only or blocked source-policy decisions.
- `tests/test_source_policy.py` covers official-documentation allowance, pirated-material blocking, and metadata-only copyrighted handling.
- Source IDs include `sklearn_ridge_docs`, `statsmodels_regression_diagnostics`, `mapie_docs`, `lifelines_docs`, and `r_survival_docs`.
- Retrieval-faithfulness tests pass without LLM calls.
