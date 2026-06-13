from __future__ import annotations

from autostats_agent.rag import backend as retrieval_backend
from autostats_agent.rag.chroma_store import ChromaUnavailable


def test_retrieval_backend_records_chroma_to_jsonl_fallback(monkeypatch) -> None:
    def _raise_chroma(*_args, **_kwargs):
        raise ChromaUnavailable("forced chroma failure")

    monkeypatch.setattr(retrieval_backend, "query_chroma_with_metadata", _raise_chroma)

    result = retrieval_backend.retrieve_evidence("ridge regression conformal prediction", backend="chroma", top_k=3)

    assert result.metadata["requested_backend"] == "chroma"
    assert result.metadata["used_backend"] == "jsonl_lexical"
    assert result.metadata["fallback_used"] is True
    assert "forced chroma failure" in result.metadata["fallback_reason"]
    assert result.metadata["retrieval_backend_requested"] == "chroma"
    assert result.metadata["retrieval_backend_used"] == "jsonl_lexical"
    assert result.metadata["retrieval_fallback_used"] is True
    assert len(result.chunks) <= 3


def test_retrieval_backend_records_missing_collection_fallback(monkeypatch) -> None:
    def _raise_missing_collection(*_args, **_kwargs):
        raise ChromaUnavailable("Chroma query failed: Collection autostats_sources does not exist.")

    monkeypatch.setattr(retrieval_backend, "query_chroma_with_metadata", _raise_missing_collection)

    result = retrieval_backend.retrieve_evidence("ridge regression conformal prediction", backend="chroma", top_k=3)

    assert result.metadata["requested_backend"] == "chroma"
    assert result.metadata["used_backend"] == "jsonl_lexical"
    assert result.metadata["fallback_used"] is True
    assert "Collection autostats_sources does not exist" in result.metadata["fallback_reason"]
