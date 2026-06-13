# ADR-003: Vector Store and Retrieval Backend

## Status

Accepted

## Context

The evidence layer must support deterministic local retrieval and optional dense or hybrid retrieval. The project also needs a backend choice that can be justified in a thesis as a trade-off among reproducibility, simplicity, metadata filtering, local execution, and scalability.

## Alternatives Considered

### Option A: JSONL Lexical Fallback

Pros:

- Fully local and deterministic.
- Requires no external service or heavyweight dependency.
- Easy to inspect, diff, and test.
- Works well for source IDs, tags, and domain terms such as VIF, HC3, MAPIE, and Cox.

Cons:

- Limited semantic recall.
- No approximate nearest-neighbor indexing.
- Ranking quality depends on lexical overlap.

### Option B: ChromaDB

Pros:

- Local-first vector store suitable for a prototype.
- Supports metadata and persistent collections.
- Easier operational setup than distributed vector databases.

Cons:

- Adds dependency and embedding-model choices.
- Dense retrieval quality still needs evaluation.
- Not the best option for large-scale multi-user deployment.

### Option C: FAISS

Pros:

- Fast and mature vector similarity search.
- Strong local ANN performance.
- Useful for high-scale embedding experiments.

Cons:

- Metadata filtering and persistence require additional design.
- More infrastructure code than the MVP needs.
- Less convenient for source-registry-driven provenance.

### Option D: Qdrant

Pros:

- Strong vector database with metadata filtering.
- Production-friendly and scalable.
- Good fit for hybrid search experiments later.

Cons:

- Adds a service dependency.
- More operational overhead for a local master's prototype.
- Harder to keep every demo offline and simple.

### Option E: Weaviate

Pros:

- Rich vector database features.
- Can integrate modules and hybrid search.
- Suitable for production RAG architectures.

Cons:

- Heavyweight for the current local MVP.
- Requires service setup and configuration.
- Adds complexity before retrieval quality baselines are established.

### Option F: PostgreSQL + pgvector

Pros:

- Good long-term fit if the project needs relational metadata plus vector search.
- Familiar production deployment pattern.
- Strong transactional and query capabilities.

Cons:

- Requires database setup.
- More operational complexity than JSONL or ChromaDB.
- Premature before the evidence schema and retrieval tests mature.

## Decision

Use JSONL lexical retrieval as the deterministic baseline. Use ChromaDB as the optional local dense retrieval backend for the MVP. Keep Qdrant and PostgreSQL + pgvector as future production-scale alternatives; FAISS and Weaviate remain possible comparison targets but are not selected for the current local prototype.

## Rationale

The local-first MVP prioritizes reproducibility, operational simplicity, and inspectability. JSONL retrieval allows every test and demo to run without network services. ChromaDB aligns with local persistence and metadata filtering without requiring a separate database server, so it is a reasonable dense retrieval backend for thesis experiments.

## Consequences

The current system can run offline and can be evaluated with retrieval-faithfulness tests. A retrieval benchmark now compares JSONL lexical retrieval, ChromaDB dense retrieval, and hybrid lexical-plus-dense retrieval over a fixed query set. If ChromaDB is unavailable, the benchmark records backend unavailability rather than failing the project.

## Relation to RAG + Agents Thesis

This decision creates a controlled retrieval baseline for studying how evidence access affects agent behavior. It also lets the thesis compare retrieval backends as part of the RAG architecture rather than assuming one vector store is intrinsically best.

## Validation or Evidence

- `vectorstore/fallback_index.jsonl` contains 2344 chunks after the latest verified ingestion.
- `src/autostats_agent/rag/retriever.py` implements lexical retrieval.
- `src/autostats_agent/rag/chroma_store.py` implements optional ChromaDB build/query behavior.
- `src/autostats_agent/rag/retrieval_benchmark.py` compares JSONL, ChromaDB, and hybrid retrieval.
- `reports/retrieval_backend_benchmark.json` and `reports/retrieval_backend_benchmark.md` record Recall@k, MRR, expected-source hit rate, latency, indexed chunks, and backend availability.
- `tests/test_retrieval_faithfulness.py` verifies method-specific retrieval behavior.
- `tests/test_retrieval_backends.py` verifies benchmark metrics and graceful Chroma unavailability.
