# ADR-004: Chunking and Ingestion Strategy

## Status

Accepted

## Context

RAG quality depends heavily on how sources are represented. AutoStats-Agent must support metadata-only sources, local curated text, official documentation notes, and future lawful excerpts while preserving source IDs, tags, ingestion status, and provenance.

## Alternatives Considered

### Option A: Source-Level Metadata Chunks

Pros:

- Appropriate for copyrighted sources that cannot be text-ingested.
- Keeps canonical references discoverable.
- Simple and provenance-safe.

Cons:

- Does not provide passage-level grounding.
- Retrieval may return bibliographic notes rather than substantive evidence.
- Requires report caveats.

### Option B: Fixed-Size Chunks

Pros:

- Easy to implement and test.
- Predictable chunk IDs.
- Works for arbitrary local `.txt` and `.md` files.

Cons:

- May split coherent sections.
- Chunk size may be suboptimal across documents.
- Needs tuning with retrieval-faithfulness tests.

### Option C: Semantic or Section-Based Chunks

Pros:

- Preserves conceptual boundaries.
- Better for official docs and methodological explanations.
- More useful for citation-style reports.

Cons:

- Requires parsers or heuristics.
- More complex to implement consistently.
- Can be brittle across source formats.

### Option D: Overlapping Chunks

Pros:

- Reduces boundary loss.
- Helps retrieval when important context spans chunk edges.
- Simple addition to fixed chunking.

Cons:

- Increases index size.
- Can duplicate evidence in retrieval results.
- Requires deduplication in reporting.

### Option E: Document-Specific Parsers

Pros:

- Highest potential quality for PDFs, docs, and notebooks.
- Can preserve page, section, and heading metadata.
- Supports richer passage citations.

Cons:

- More implementation burden.
- Requires source-specific maintenance.
- Premature while only a small number of text notes are ingested.

## Decision

Maintain source-level metadata chunks for metadata-only sources. Use local text chunks for official docs and open-access text when lawful snippets or notes are available. Preserve `source_id`, title, methodology tags, objective tags, software ecosystem, ingestion status, and local path in every chunk. Current fixed chunk size is 900 characters with 120-character overlap; these values are accepted as MVP defaults and should be tuned with retrieval-faithfulness tests.

## Rationale

This strategy supports both the current metadata-heavy registry and the transition toward passage-grounded RAG. The chosen chunk size is small enough for focused retrieval snippets and large enough to preserve implementation rules in curated notes. Overlap reduces context loss without materially increasing the small MVP index.

## Consequences

The system can already distinguish metadata-only from text-ingested evidence. However, it cannot yet provide robust page-level or section-level citations for most sources. Future work should add section-aware parsing for official documentation and lawful open-access texts.

## Relation to RAG + Agents Thesis

This decision makes source representation a measurable part of the RAG study. The thesis can compare metadata chunks, fixed chunks, and section-aware chunks by their effect on Librarian retrieval and Validator approval.

## Validation or Evidence

- `src/autostats_agent/rag/chunker.py`
- `src/autostats_agent/config.py` sets `chunk_size=900` and `chunk_overlap=120`.
- `PYTHONPATH=src .venv/bin/python -m autostats_agent.ingest` indexed 2344 chunks in the latest verified run.
- `tests/test_source_registry.py` validates source schema and local text paths.
