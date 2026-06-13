# Retrieval Backend Benchmark

| Backend | Available | Chunks | Recall@k | MRR | Hit Rate | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| jsonl_lexical | True | 2374 | 0.629 | 0.821 | 1.000 | 0.1512 |
| chroma_dense | True | 2374 | 0.350 | 0.762 | 0.857 | 0.0056 |
| hybrid_lexical_chroma | True | 2374 | 0.493 | 0.814 | 1.000 | 0.1715 |

JSONL lexical retrieval remains the deterministic baseline. ChromaDB is optional and is marked unavailable when the dependency or local embedding path is absent.

Chroma reproducibility metadata: collection=autostats_sources, model=all-MiniLM-L6-v2, device=cpu, normalize_embeddings=True.
