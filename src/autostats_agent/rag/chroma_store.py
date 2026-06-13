"""Optional ChromaDB retrieval backend."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

from autostats_agent.config import get_settings
from autostats_agent.contracts import EvidenceChunk


COLLECTION_NAME = "autostats_sources"
EMBEDDING_FAMILY = "sentence_transformer"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_NORMALIZE = True


class ChromaUnavailable(RuntimeError):
    """Raised when the optional ChromaDB backend cannot be used."""


def chroma_available() -> bool:
    try:
        import chromadb  # noqa: F401

        return True
    except Exception:
        return False


def load_fallback_chunks(index_path: Path | None = None) -> list[EvidenceChunk]:
    settings = get_settings()
    path = index_path or settings.fallback_index_path
    if not path.exists():
        from autostats_agent.ingest import build_index

        build_index()
    chunks: list[EvidenceChunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunks.append(EvidenceChunk(**json.loads(line)))
    return chunks


def build_chroma_index(chunks: list[EvidenceChunk] | None = None, persist_dir: Path | None = None) -> dict[str, Any]:
    chunks = chunks or load_fallback_chunks()
    settings = get_settings()
    persist_dir = persist_dir or settings.vectorstore_dir / "chroma"
    try:
        client, embedding_metadata = _chroma_client_and_metadata(persist_dir)
    except ChromaUnavailable as exc:
        return _build_failure_metadata(persist_dir, str(exc))
    try:
        _delete_collection_if_present(client)
        collection = client.get_or_create_collection(
            COLLECTION_NAME,
            embedding_function=embedding_metadata["embedding_function"],
        )
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[_metadata(chunk) for chunk in chunks],
        )
        return _public_metadata(
            {
                "backend": "chroma",
                "available": True,
                "indexed_chunks": len(chunks),
                **embedding_metadata,
            }
        )
    except Exception as exc:
        return _build_failure_metadata(persist_dir, f"Chroma index build failed: {exc}", embedding_metadata)


def query_chroma(query: str, top_k: int = 8, persist_dir: Path | None = None) -> list[EvidenceChunk]:
    chunks, _ = _query_chroma_with_metadata(query, top_k=top_k, persist_dir=persist_dir)
    return chunks


def query_chroma_with_metadata(
    query: str,
    top_k: int = 8,
    persist_dir: Path | None = None,
) -> tuple[list[EvidenceChunk], dict[str, Any]]:
    return _query_chroma_with_metadata(query, top_k=top_k, persist_dir=persist_dir)


def _query_chroma_with_metadata(
    query: str,
    top_k: int = 8,
    persist_dir: Path | None = None,
) -> tuple[list[EvidenceChunk], dict[str, Any]]:
    settings = get_settings()
    persist_dir = persist_dir or settings.vectorstore_dir / "chroma"
    try:
        client, embedding_metadata = _chroma_client_and_metadata(persist_dir)
    except ChromaUnavailable:
        raise
    try:
        collection = client.get_collection(
            COLLECTION_NAME,
            embedding_function=embedding_metadata["embedding_function"],
        )
        raw = collection.query(query_texts=[query], n_results=top_k)
    except Exception as exc:
        raise ChromaUnavailable(f"Chroma query failed: {exc}") from exc

    ids = raw.get("ids", [[]])[0]
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0] if raw.get("distances") else [None] * len(ids)
    chunks: list[EvidenceChunk] = []
    for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
        score = 0.0 if distance is None else 1.0 / (1.0 + float(distance))
        chunks.append(
            EvidenceChunk(
                chunk_id=chunk_id,
                source_id=metadata.get("source_id", ""),
                title=metadata.get("title", ""),
                text=document,
                methodology_tags=_split_metadata_list(metadata.get("methodology_tags", "")),
                objective_tags=_split_metadata_list(metadata.get("objective_tags", "")),
                software_ecosystem=metadata.get("software_ecosystem", "general"),
                reliability_tier=metadata.get("reliability_tier", "unknown"),
                evidence_status=metadata.get("evidence_status", "metadata_only"),
                local_path=metadata.get("local_path", ""),
                provenance_type=metadata.get("provenance_type", "unclassified"),
                text_representation=metadata.get("text_representation", "metadata_only"),
                source_word_count=int(metadata.get("source_word_count", 0) or 0),
                chunk_word_count=int(metadata.get("chunk_word_count", 0) or 0),
                retrieval_ready=str(metadata.get("retrieval_ready", "False")).lower() == "true",
                score=round(score, 6),
            )
        )
    if not chunks:
        raise ChromaUnavailable("Chroma returned no chunks.")
    query_metadata = _public_metadata(
        {
            "backend": "chroma",
            "available": True,
            "retrieved_chunks": len(chunks),
            "top_k": top_k,
            **embedding_metadata,
        }
    )
    return chunks, query_metadata


def _metadata(chunk: EvidenceChunk) -> dict[str, str]:
    return {
        "source_id": chunk.source_id,
        "title": chunk.title,
        "methodology_tags": ",".join(chunk.methodology_tags),
        "objective_tags": ",".join(chunk.objective_tags),
        "software_ecosystem": chunk.software_ecosystem,
        "reliability_tier": chunk.reliability_tier,
        "evidence_status": chunk.evidence_status,
        "local_path": chunk.local_path or "",
        "provenance_type": chunk.provenance_type,
        "text_representation": chunk.text_representation,
        "source_word_count": str(chunk.source_word_count),
        "chunk_word_count": str(chunk.chunk_word_count),
        "retrieval_ready": str(chunk.retrieval_ready),
    }


def _split_metadata_list(value: str) -> list[str]:
    return [item for item in str(value).split(",") if item]


def _chroma_client_and_metadata(persist_dir: Path) -> tuple[Any, dict[str, Any]]:
    try:
        import chromadb  # type: ignore
    except Exception as exc:
        raise ChromaUnavailable(f"chromadb is not installed: {exc}") from exc
    embedding_function, embedding_metadata = _embedding_function()
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client, {
        "collection": COLLECTION_NAME,
        "persist_dir": str(persist_dir),
        **embedding_metadata,
        "embedding_function": embedding_function,
    }


def _embedding_function() -> tuple[Any, dict[str, Any]]:
    try:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction  # type: ignore
    except Exception as exc:
        raise ChromaUnavailable(f"Chroma SentenceTransformer embedding is unavailable: {exc}") from exc

    constructor_kwargs: dict[str, Any] = {
        "model_name": EMBEDDING_MODEL_NAME,
        "device": EMBEDDING_DEVICE,
    }
    actual_normalization = False
    try:
        signature = inspect.signature(SentenceTransformerEmbeddingFunction.__init__)
        if "normalize_embeddings" in signature.parameters:
            constructor_kwargs["normalize_embeddings"] = EMBEDDING_NORMALIZE
            actual_normalization = EMBEDDING_NORMALIZE
    except (TypeError, ValueError):
        pass

    try:
        embedding_function = SentenceTransformerEmbeddingFunction(**constructor_kwargs)
    except Exception as exc:
        raise ChromaUnavailable(f"Explicit SentenceTransformer embedding configuration failed: {exc}") from exc

    return embedding_function, {
        "embedding_family": EMBEDDING_FAMILY,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "embedding_device": EMBEDDING_DEVICE,
        "embedding_normalization": actual_normalization,
    }


def _delete_collection_if_present(client: Any) -> None:
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def _build_failure_metadata(
    persist_dir: Path,
    reason: str,
    embedding_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _public_metadata(
        {
            "backend": "chroma",
            "available": False,
            "indexed_chunks": 0,
            "persist_dir": str(persist_dir),
            "collection": COLLECTION_NAME,
            "reason": reason,
            **(embedding_metadata or _default_embedding_metadata(str(persist_dir))),
        }
    )


def _default_embedding_metadata(persist_dir: str) -> dict[str, Any]:
    return {
        "collection": COLLECTION_NAME,
        "persist_dir": persist_dir,
        "embedding_family": EMBEDDING_FAMILY,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "embedding_device": EMBEDDING_DEVICE,
        "embedding_normalization": False,
    }


def _public_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metadata.items() if key != "embedding_function"}
