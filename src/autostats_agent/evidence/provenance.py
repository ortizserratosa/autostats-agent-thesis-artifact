"""Provenance and text-depth classification for registry sources."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from autostats_agent.config import get_settings
from autostats_agent.contracts import SourceRecord


LOCAL_EXTENSIONS = (".md", ".txt", ".rst")
SUMMARY_NOTE_MAX_WORDS = 200
MIN_RETRIEVAL_WORDS = 150


@dataclass(frozen=True)
class ProvenanceAssessment:
    provenance_type: str
    text_representation: str
    word_count: int
    char_count: int
    retrieval_ready: bool


def resolve_local_source_text(root: Path, source: SourceRecord) -> str | None:
    if source.local_path:
        path = Path(source.local_path)
        if not path.is_absolute():
            path = get_settings().project_root / path
        if path.exists() and path.suffix.lower() in LOCAL_EXTENSIONS:
            return path.read_text(encoding="utf-8")
    for extension in LOCAL_EXTENSIONS:
        candidates = [
            root / f"{source.source_id}{extension}",
            root / "text" / f"{source.source_id}{extension}",
        ]
        for path in candidates:
            if path.exists():
                return path.read_text(encoding="utf-8")
    return None


def assess_source_text(
    source: SourceRecord,
    text: str | None,
    *,
    text_origin: str | None = None,
) -> ProvenanceAssessment:
    normalized = " ".join((text or "").split())
    char_count = len(normalized)
    word_count = len(normalized.split())
    if not normalized:
        provenance_type = "policy_blocked" if text_origin == "policy_blocked" else "registry_metadata"
        return ProvenanceAssessment(
            provenance_type=provenance_type,
            text_representation="metadata_only",
            word_count=0,
            char_count=0,
            retrieval_ready=False,
        )
    if source.ingestion_status == "ingested_local_excerpt":
        return ProvenanceAssessment(
            provenance_type="user_local_excerpt",
            text_representation="local_excerpt",
            word_count=word_count,
            char_count=char_count,
            retrieval_ready=word_count >= MIN_RETRIEVAL_WORDS,
        )

    origin = _normalize_text_origin(text_origin)
    if origin == "local_curated_text":
        provenance_type = _classify_local_derived_provenance(source)
        text_representation = "summary_note" if word_count <= SUMMARY_NOTE_MAX_WORDS else "derived_excerpt"
        return ProvenanceAssessment(
            provenance_type=provenance_type,
            text_representation=text_representation,
            word_count=word_count,
            char_count=char_count,
            retrieval_ready=False,
        )

    if origin == "remote_summary" or word_count < MIN_RETRIEVAL_WORDS:
        return ProvenanceAssessment(
            provenance_type="remote_summary",
            text_representation="summary_note",
            word_count=word_count,
            char_count=char_count,
            retrieval_ready=False,
        )

    return ProvenanceAssessment(
        provenance_type=_classify_full_text_provenance(source, text_origin=origin),
        text_representation="full_text",
        word_count=word_count,
        char_count=char_count,
        retrieval_ready=True,
    )


def _classify_full_text_provenance(source: SourceRecord, *, text_origin: str | None) -> str:
    source_type = source.source_type.lower()
    url = source.url.lower()
    if source_type == "vignette":
        return "vignette_full_text"
    if source_type in {"official_docs", "docs", "tutorial", "repo"}:
        return "official_full_text"
    if source_type in {"open_access_paper", "open_textbook", "preprint"}:
        return "open_access_full_text"
    if any(marker in url for marker in ("arxiv.org", "jmlr.org", "jstatsoft.org", "openreview.net", "otexts.com", "statlearning.com", "mixtape.scunning.com")):
        return "open_access_full_text"
    if text_origin in {"remote_raw_text", "remote_html_text", "remote_pdf_text"}:
        return "remote_full_text"
    return "local_full_text"


def _normalize_text_origin(text_origin: str | None) -> str:
    if text_origin == "remote_text":
        return "remote_raw_text"
    return text_origin or "local_curated_text"


def _classify_local_derived_provenance(source: SourceRecord) -> str:
    source_type = source.source_type.lower()
    url = source.url.lower()
    if source_type in {"official_docs", "docs", "tutorial", "repo", "vignette"}:
        return "official_doc_derived_excerpt"
    if source_type in {"open_access_paper", "preprint", "open_textbook"}:
        return "open_access_derived_excerpt"
    if any(marker in url for marker in ("arxiv.org", "jmlr.org", "jstatsoft.org", "openreview.net", "otexts.com", "statlearning.com", "mixtape.scunning.com")):
        return "open_access_derived_excerpt"
    return "local_curated_note"