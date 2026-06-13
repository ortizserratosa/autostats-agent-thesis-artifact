# ADR-013: Source Discovery and Copyright Policy

## Status

Accepted

## Context

The RAG corpus must expand while remaining lawful, reproducible, and honest about passage grounding. The project uses canonical statistical references, official software documentation, open-access papers, and curated local notes. It must not ingest pirated PDFs or unauthorized copyrighted books.

## Alternatives Considered

### Option A: Ingest Everything Reachable

Pros:

- Maximizes apparent retrieval coverage.
- Reduces manual curation effort.

Cons:

- High copyright and provenance risk.
- Makes thesis claims ethically and legally fragile.
- Encourages uncontrolled source discovery.

### Option B: Metadata-Only Registry

Pros:

- Very low copyright risk.
- Easy to maintain.
- Keeps canonical sources visible.

Cons:

- Limits passage-grounded RAG.
- Weakens retrieval-faithfulness experiments.
- Provides less evidence for agentic report grounding.

### Option C: Lawful Curated Text Ingestion

Pros:

- Balances legal safety and useful RAG coverage.
- Prioritizes official docs, open-access papers, arXiv, vignettes, open textbooks, author-hosted notes, and user-provided lawful excerpts.
- Allows metadata-only canonical copyrighted references to remain as anchors.

Cons:

- Slower than broad crawling.
- Coverage remains incomplete.
- Requires explicit source-status tracking.

## Decision

Use lawful curated text ingestion. Official documentation, official package vignettes, open-access papers, arXiv papers, open textbooks, author-hosted legal notes, and user-provided lawful excerpts may be text-ingested. Copyrighted books, paywalled references, and unclear-license PDFs remain metadata-only unless lawful excerpts are supplied. Pirated or unauthorized copyrighted material is blocked.

No broad autonomous web crawler is part of the MVP. Source discovery is controlled by registry entries and explicit local curated notes.

## Rationale

The thesis needs a credible RAG corpus, not merely a large one. Explicit source policy makes the evidence layer auditable and prevents the system from claiming passage-grounded support where only metadata exists.

## Consequences

The registry now records 268 sources. The latest verified ingestion report includes 125 full-text sources, 19 summary-note sources, 123 metadata-only sources, and 65 policy-blocked sources. This improves retrieval experiments but still does not justify a claim of exhaustive passage-grounded RAG over the full registry.

## Relation to RAG + Agents Thesis

RAG quality depends on evidence provenance. The policy gives the Librarian and Validator a defensible source base and lets the thesis discuss the difference between source-aware retrieval and passage-grounded retrieval.

## Validation or Evidence

- `src/autostats_agent/evidence/source_policy.py`
- `scripts/inspect_sources.py --policy-check`
- `scripts/ingest_open_sources.py --dry-run`
- `tests/test_source_policy.py`
- `data/rag_sources/source_registry.yaml`
