from __future__ import annotations

from autostats_agent.rag.retrieval_benchmark import BENCHMARK_QUERIES, run_retrieval_benchmark


def test_retrieval_benchmark_reports_required_metrics() -> None:
    result = run_retrieval_benchmark(top_k=8)
    assert result["query_count"] == len(BENCHMARK_QUERIES)
    assert result["chroma_build"]["collection"] == "autostats_sources"
    assert result["chroma_build"]["embedding_family"] == "sentence_transformer"
    assert result["chroma_build"]["embedding_model_name"] == "all-MiniLM-L6-v2"
    assert result["chroma_build"]["embedding_device"] == "cpu"
    assert "embedding_normalization" in result["chroma_build"]
    backends = {item["backend"]: item for item in result["backends"]}
    lexical = backends["jsonl_lexical"]
    assert lexical["available"] is True
    assert lexical["indexed_chunks"] > 0
    assert 0 <= lexical["recall_at_k"] <= 1
    assert 0 <= lexical["mrr"] <= 1
    assert 0 <= lexical["expected_source_hit_rate"] <= 1
    assert "chroma_dense" in backends
    assert "hybrid_lexical_chroma" in backends
    chroma = backends["chroma_dense"]
    assert chroma["collection"] == "autostats_sources"
    assert chroma["embedding_model_name"] == "all-MiniLM-L6-v2"
