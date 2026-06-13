"""Lawful source-ingestion policy helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from autostats_agent.contracts import SourceRecord


ALLOWED_SOURCE_TYPES = {
    "official_docs",
    "docs",
    "tutorial",
    "open_access_paper",
    "preprint",
    "open_textbook",
    "vignette",
    "repo",
}

BLOCKED_MARKERS = [
    "pirated",
    "unauthorized",
    "illegal copy",
    "shadow library",
]

METADATA_ONLY_MARKERS = [
    "metadata only",
    "paywalled",
    "copyrighted",
    "unclear",
]

OPEN_ACCESS_MARKERS = [
    "open-access",
    "open access",
    "official public page",
    "official repository",
    "official documentation",
    "official docs",
    "open textbook",
    "oer",
    "cran vignette",
    "journal of statistical software",
    "arxiv",
    "jmlr",
    "creativecommons",
    "cc-by",
]

OPEN_ACCESS_DOMAINS = {
    "arxiv.org",
    "cran.r-project.org",
    "jmlr.org",
    "jstatsoft.org",
    "mapie.readthedocs.io",
    "mixtape.scunning.com",
    "otexts.com",
    "raw.githubusercontent.com",
    "scikit-learn.org",
    "statlearning.com",
    "statsmodels.org",
}


@dataclass(frozen=True)
class SourcePolicyDecision:
    source_id: str
    text_ingestion_allowed: bool
    recommended_status: str
    reason: str


def evaluate_source_policy(source: SourceRecord | dict[str, Any]) -> SourcePolicyDecision:
    record = source if isinstance(source, SourceRecord) else SourceRecord(**source)
    text = " ".join(
        [
            record.source_id,
            record.title,
            record.source_type,
            record.license_or_access_notes,
            record.notes,
            record.url,
        ]
    ).lower()
    if any(marker in text for marker in BLOCKED_MARKERS):
        return SourcePolicyDecision(
            source_id=record.source_id,
            text_ingestion_allowed=False,
            recommended_status="skipped_copyright",
            reason="Blocked marker indicates pirated or unauthorized copyrighted material.",
        )
    if record.ingestion_status == "metadata_only" and any(marker in text for marker in METADATA_ONLY_MARKERS):
        return SourcePolicyDecision(
            source_id=record.source_id,
            text_ingestion_allowed=False,
            recommended_status="metadata_only",
            reason="Copyright, paywall, or unclear access notes require metadata-only handling.",
        )
    if record.ingestion_status == "ingested_local_excerpt":
        return SourcePolicyDecision(
            source_id=record.source_id,
            text_ingestion_allowed=True,
            recommended_status="ingested_local_excerpt",
            reason="User-provided local excerpt is explicitly tracked separately from open-source ingestion.",
        )
    if _has_open_or_official_access_basis(record, text):
        return SourcePolicyDecision(
            source_id=record.source_id,
            text_ingestion_allowed=True,
            recommended_status="ingested_text" if record.local_path else record.ingestion_status,
            reason="Recorded notes and URL indicate a lawful official or open-access basis for text ingestion.",
        )
    if any(marker in text for marker in METADATA_ONLY_MARKERS):
        return SourcePolicyDecision(
            source_id=record.source_id,
            text_ingestion_allowed=False,
            recommended_status="metadata_only",
            reason="Copyright, paywall, or unclear access notes require metadata-only handling.",
        )
    return SourcePolicyDecision(
        source_id=record.source_id,
        text_ingestion_allowed=False,
        recommended_status="metadata_only",
        reason="No explicit open or official access basis is recorded for text ingestion.",
    )


def text_ingestion_allowed(source: SourceRecord | dict[str, Any]) -> bool:
    return evaluate_source_policy(source).text_ingestion_allowed


def _has_open_or_official_access_basis(record: SourceRecord, text: str) -> bool:
    if record.source_type in ALLOWED_SOURCE_TYPES:
        return True
    if any(marker in text for marker in OPEN_ACCESS_MARKERS):
        return True
    host = urlparse(record.url).netloc.lower()
    return any(domain in host for domain in OPEN_ACCESS_DOMAINS)
