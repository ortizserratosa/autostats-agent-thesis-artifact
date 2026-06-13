"""Retrieval backend selection with Chroma-to-JSONL fallback metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from autostats_agent.contracts import EvidenceChunk
from autostats_agent.rag.chroma_store import ChromaUnavailable, load_fallback_chunks, query_chroma_with_metadata
from autostats_agent.rag.retriever import Retriever


@dataclass
class RetrievalResult:
    chunks: list[EvidenceChunk]
    metadata: dict[str, Any]


def retrieve_evidence(query: str, *, backend: str = "auto", top_k: int = 10) -> RetrievalResult:
    """Retrieve evidence and record whether Chroma or JSONL was used."""

    requested_backend = backend
    indexed_chunks = _fallback_chunk_count()
    metadata: dict[str, Any] = _sync_metadata_aliases(
        {
            "requested_backend": requested_backend,
            "used_backend": None,
            "fallback_used": False,
            "fallback_reason": None,
            "indexed_chunks": indexed_chunks,
            "top_k": top_k,
        }
    )
    if backend not in {"auto", "chroma", "jsonl"}:
        raise ValueError("retrieval backend must be one of: auto, chroma, jsonl")

    if backend in {"auto", "chroma"}:
        try:
            chunks, chroma_metadata = query_chroma_with_metadata(query, top_k=top_k)
            if chunks:
                metadata["used_backend"] = "chroma"
                metadata["retrieved_chunks"] = len(chunks)
                metadata.update(chroma_metadata)
                _sync_metadata_aliases(metadata)
                return RetrievalResult(chunks=chunks, metadata=metadata)
            raise ChromaUnavailable("Chroma returned no chunks.")
        except Exception as exc:
            metadata["fallback_used"] = True
            metadata["fallback_reason"] = str(exc)
            _sync_metadata_aliases(metadata)

    chunks = Retriever().query(query, top_k=top_k)
    metadata["used_backend"] = "jsonl_lexical"
    metadata["retrieved_chunks"] = len(chunks)
    _sync_metadata_aliases(metadata)
    return RetrievalResult(chunks=chunks, metadata=metadata)


def _fallback_chunk_count() -> int:
    try:
        return len(load_fallback_chunks())
    except Exception:
        return 0


def _sync_metadata_aliases(metadata: dict[str, Any]) -> dict[str, Any]:
    metadata["retrieval_backend_requested"] = metadata.get("requested_backend")
    metadata["retrieval_backend_used"] = metadata.get("used_backend")
    metadata["retrieval_fallback_used"] = metadata.get("fallback_used")
    metadata["retrieval_fallback_reason"] = metadata.get("fallback_reason")
    return metadata
