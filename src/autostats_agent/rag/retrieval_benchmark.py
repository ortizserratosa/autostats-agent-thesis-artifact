"""Benchmark lexical JSONL retrieval against optional dense backends."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from autostats_agent.config import get_settings
from autostats_agent.contracts import EvidenceChunk
from autostats_agent.rag.chroma_store import ChromaUnavailable, build_chroma_index, load_fallback_chunks, query_chroma
from autostats_agent.rag.retriever import Retriever


@dataclass(frozen=True)
class BenchmarkQuery:
    query: str
    expected_source_ids: set[str]


BENCHMARK_QUERIES = [
    BenchmarkQuery("severe multicollinearity ridge regularization", {"sklearn_ridge_docs", "sklearn_ridgecv_docs", "r_glmnet_docs", "ridge_hoerl_kennard"}),
    BenchmarkQuery("heteroscedasticity robust standard errors HC3", {"statsmodels_regression_diagnostics", "statsmodels_robust_covariance_docs", "r_sandwich_docs", "r_lmtest_docs"}),
    BenchmarkQuery("split conformal prediction calibration coverage", {"mapie_docs", "mapie_regression_docs", "angelopoulos_bates_conformal", "cqr"}),
    BenchmarkQuery("right censored survival Cox proportional hazards", {"lifelines_docs", "r_survival_docs", "scikit_survival_docs", "cox_life_tables"}),
    BenchmarkQuery("tabular gradient boosting versus deep learning", {"gbdt_vs_dl_tabular", "xgboost_docs", "lightgbm_docs", "catboost_docs", "sklearn_hist_gradient_boosting_docs"}),
    BenchmarkQuery("cross-validation model selection bias nested CV", {"nested_cv_varma_simon", "cawley_talbot_selection_bias", "sklearn_cross_validation_docs", "sklearn_grid_search_docs"}),
    BenchmarkQuery("leakage prevention split-aware preprocessing pipeline", {"sklearn_pipeline_docs", "sklearn_model_selection", "leakage_kaufman", "nested_cv_varma_simon"}),
]


def run_retrieval_benchmark(top_k: int = 8) -> dict:
    chunks = load_fallback_chunks()
    lexical = _run_backend("jsonl_lexical", lambda query: Retriever().query(query, top_k=top_k), len(chunks), top_k)
    chroma_build = build_chroma_index(chunks)
    chroma_metadata = _benchmark_metadata(chroma_build)
    if chroma_build.get("available"):
        chroma = _run_backend(
            "chroma_dense",
            lambda query: query_chroma(query, top_k=top_k),
            chroma_build["indexed_chunks"],
            top_k,
            metadata=chroma_metadata,
        )
        hybrid = _run_backend(
            "hybrid_lexical_chroma",
            lambda query: _hybrid_query(query, top_k=top_k),
            chroma_build["indexed_chunks"],
            top_k,
            metadata=chroma_metadata,
        )
    else:
        chroma = _unavailable_backend(
            "chroma_dense",
            len(chunks),
            chroma_build.get("reason", "Chroma unavailable."),
            metadata=chroma_metadata,
        )
        hybrid = _unavailable_backend(
            "hybrid_lexical_chroma",
            len(chunks),
            chroma_build.get("reason", "Chroma unavailable."),
            metadata=chroma_metadata,
        )
    return {
        "top_k": top_k,
        "query_count": len(BENCHMARK_QUERIES),
        "queries": [
            {"query": item.query, "expected_source_ids": sorted(item.expected_source_ids)}
            for item in BENCHMARK_QUERIES
        ],
        "chroma_build": chroma_build,
        "backends": [lexical, chroma, hybrid],
    }


def write_benchmark_reports(result: dict | None = None) -> dict[str, str]:
    settings = get_settings()
    result = result or run_retrieval_benchmark()
    json_path = settings.reports_dir / "retrieval_backend_benchmark.json"
    md_path = settings.reports_dir / "retrieval_backend_benchmark.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(_render_markdown(result), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def _run_backend(
    backend_name: str,
    query_fn: Callable[[str], list[EvidenceChunk]],
    indexed_chunks: int,
    top_k: int,
    metadata: dict | None = None,
) -> dict:
    query_results = []
    recall_values: list[float] = []
    mrr_values: list[float] = []
    hit_values: list[float] = []
    latencies: list[float] = []
    for item in BENCHMARK_QUERIES:
        started = time.perf_counter()
        try:
            results = query_fn(item.query)
            available = True
            error = None
        except ChromaUnavailable as exc:
            return _unavailable_backend(backend_name, indexed_chunks, str(exc), metadata=metadata)
        latency = time.perf_counter() - started
        source_ids = [chunk.source_id for chunk in results]
        metrics = _evaluate(source_ids, item.expected_source_ids)
        recall_values.append(metrics["recall_at_k"])
        mrr_values.append(metrics["mrr"])
        hit_values.append(metrics["expected_source_hit"])
        latencies.append(latency)
        query_results.append(
            {
                "query": item.query,
                "expected_source_ids": sorted(item.expected_source_ids),
                "retrieved_source_ids": source_ids,
                "latency_seconds": latency,
                **metrics,
            }
        )
    return {
        "backend": backend_name,
        "available": available,
        "error": error,
        "indexed_chunks": indexed_chunks,
        "top_k": top_k,
        "recall_at_k": statistics.mean(recall_values),
        "mrr": statistics.mean(mrr_values),
        "expected_source_hit_rate": statistics.mean(hit_values),
        "latency_seconds_mean": statistics.mean(latencies),
        "latency_seconds_max": max(latencies),
        "queries": query_results,
        **(metadata or {}),
    }


def _unavailable_backend(backend_name: str, indexed_chunks: int, reason: str, metadata: dict | None = None) -> dict:
    return {
        "backend": backend_name,
        "available": False,
        "error": reason,
        "indexed_chunks": indexed_chunks,
        "top_k": None,
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "expected_source_hit_rate": 0.0,
        "latency_seconds_mean": None,
        "latency_seconds_max": None,
        "queries": [],
        **(metadata or {}),
    }


def _evaluate(retrieved_source_ids: list[str], expected_source_ids: set[str]) -> dict[str, float]:
    retrieved = list(dict.fromkeys(retrieved_source_ids))
    hits = [source_id for source_id in retrieved if source_id in expected_source_ids]
    recall = len(set(hits)) / max(len(expected_source_ids), 1)
    reciprocal_rank = 0.0
    for index, source_id in enumerate(retrieved, start=1):
        if source_id in expected_source_ids:
            reciprocal_rank = 1.0 / index
            break
    return {
        "recall_at_k": recall,
        "mrr": reciprocal_rank,
        "expected_source_hit": 1.0 if hits else 0.0,
    }


def _hybrid_query(query: str, top_k: int) -> list[EvidenceChunk]:
    lexical = Retriever().query(query, top_k=top_k * 2)
    dense = query_chroma(query, top_k=top_k * 2)
    merged: dict[str, EvidenceChunk] = {}
    for weight, chunks in [(0.55, lexical), (0.45, dense)]:
        max_score = max((chunk.score for chunk in chunks), default=1.0) or 1.0
        for rank, chunk in enumerate(chunks, start=1):
            key = chunk.chunk_id
            normalized = (chunk.score / max_score) + (1.0 / rank)
            if key not in merged:
                merged[key] = EvidenceChunk(**chunk.model_dump())
                merged[key].score = 0.0
            merged[key].score += round(weight * normalized, 6)
    return sorted(merged.values(), key=lambda chunk: chunk.score, reverse=True)[:top_k]


def _render_markdown(result: dict) -> str:
    lines = [
        "# Retrieval Backend Benchmark",
        "",
        "| Backend | Available | Chunks | Recall@k | MRR | Hit Rate | Mean Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for backend in result["backends"]:
        latency = backend["latency_seconds_mean"]
        latency_text = "" if latency is None else f"{latency:.4f}"
        lines.append(
            f"| {backend['backend']} | {backend['available']} | {backend['indexed_chunks']} | "
            f"{backend['recall_at_k']:.3f} | {backend['mrr']:.3f} | "
            f"{backend['expected_source_hit_rate']:.3f} | {latency_text} |"
        )
    lines.extend(
        [
            "",
            "JSONL lexical retrieval remains the deterministic baseline. ChromaDB is optional and is marked unavailable when the dependency or local embedding path is absent.",
            "",
            _render_chroma_build_note(result.get("chroma_build") or {}),
            "",
        ]
    )
    return "\n".join(lines)


def _benchmark_metadata(chroma_build: dict) -> dict:
    keys = [
        "collection",
        "persist_dir",
        "embedding_family",
        "embedding_model_name",
        "embedding_device",
        "embedding_normalization",
    ]
    return {key: chroma_build[key] for key in keys if key in chroma_build}


def _render_chroma_build_note(chroma_build: dict) -> str:
    if not chroma_build:
        return ""
    collection = chroma_build.get("collection", "unknown")
    model_name = chroma_build.get("embedding_model_name", "unknown")
    device = chroma_build.get("embedding_device", "unknown")
    normalized = chroma_build.get("embedding_normalization", False)
    return (
        "Chroma reproducibility metadata: "
        f"collection={collection}, model={model_name}, device={device}, normalize_embeddings={normalized}."
    )
