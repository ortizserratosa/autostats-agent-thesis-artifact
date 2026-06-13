"""Structured access to the source registry."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from autostats_agent.config import get_settings
from autostats_agent.contracts import SourceRecord
from autostats_agent.evidence.provenance import assess_source_text, resolve_local_source_text
from autostats_agent.rag.loader import load_registry


REQUIRED_FIELDS = {
    "source_id",
    "title",
    "authors_or_organization",
    "year",
    "source_type",
    "reliability_tier",
    "methodology_tags",
    "software_ecosystem",
    "url",
    "license_or_access_notes",
    "ingestion_status",
    "local_path",
    "notes",
}


class SourceRegistry:
    """Convenience wrapper around `source_registry.yaml`."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_settings().registry_path
        self.sources = load_registry(self.path)
        self.by_id = {source.source_id: source for source in self.sources}

    def get(self, source_id: str) -> SourceRecord | None:
        return self.by_id.get(source_id)

    def status_counts(self) -> dict[str, int]:
        return dict(Counter(source.ingestion_status for source in self.sources))

    def ecosystem_counts(self) -> dict[str, int]:
        return dict(Counter(source.software_ecosystem for source in self.sources))

    def sources_by_status(self, status: str) -> list[SourceRecord]:
        return [source for source in self.sources if source.ingestion_status == status]

    def ingestible_sources(self) -> list[SourceRecord]:
        return [
            source
            for source in self.sources
            if source.ingestion_status
            in {"open_access_pending_ingestion", "official_docs_pending_ingestion", "ingested_text", "ingested_local_excerpt"}
        ]

    def ingested_text_sources(self) -> list[SourceRecord]:
        return [
            source
            for source in self.sources
            if source.ingestion_status in {"ingested_text", "ingested_local_excerpt"} and source.local_path
        ]

    def provenance_profile(self, source_id: str) -> dict[str, object] | None:
        for profile in self._provenance_profiles():
            if profile["source_id"] == source_id:
                return profile
        return None

    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        for source in self.sources:
            raw = source.model_dump()
            missing = sorted(field for field in REQUIRED_FIELDS if field not in raw or raw[field] in (None, ""))
            # `local_path` may be empty for metadata-only and pending sources, but the field must exist.
            missing = [field for field in missing if field != "local_path"]
            if missing:
                errors.append(f"{source.source_id}: missing {', '.join(missing)}")
            if source.ingestion_status in {"ingested_text", "ingested_local_excerpt"}:
                local_path = Path(source.local_path or "")
                if not local_path.is_absolute():
                    local_path = get_settings().project_root / local_path
                if not local_path.exists():
                    errors.append(f"{source.source_id}: local_path does not exist: {source.local_path}")
        return errors

    def summary(self) -> dict:
        provenance_profiles = self._provenance_profiles()
        return {
            "total_sources": len(self.sources),
            "status_counts": self.status_counts(),
            "ecosystem_counts": self.ecosystem_counts(),
            "ingested_text_source_ids": [source.source_id for source in self.ingested_text_sources()],
            "text_representation_counts": dict(Counter(profile["text_representation"] for profile in provenance_profiles)),
            "provenance_type_counts": dict(Counter(profile["provenance_type"] for profile in provenance_profiles)),
            "retrieval_ready_source_ids": [
                profile["source_id"]
                for profile in provenance_profiles
                if profile["retrieval_ready"]
            ],
            "validation_errors": self.validation_errors(),
        }

    def _provenance_profiles(self) -> list[dict[str, object]]:
        report_profiles = self._report_backed_profiles()
        if report_profiles:
            return report_profiles

        root = get_settings().rag_sources_dir
        profiles: list[dict[str, object]] = []
        for source in self.sources:
            local_text = resolve_local_source_text(root, source)
            assessment = assess_source_text(
                source,
                local_text,
                text_origin="local_curated_text" if local_text else "metadata_only",
            )
            profiles.append(
                {
                    "source_id": source.source_id,
                    "provenance_type": assessment.provenance_type,
                    "text_representation": assessment.text_representation,
                    "word_count": assessment.word_count,
                    "retrieval_ready": assessment.retrieval_ready,
                }
            )
        return profiles


    def _report_backed_profiles(self) -> list[dict[str, object]]:
        report_path = get_settings().reports_dir / "ingestion_build_report.json"
        if not report_path.exists():
            return []
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        sources = payload.get("sources")
        if not isinstance(sources, list):
            return []
        profiles: list[dict[str, object]] = []
        for item in sources:
            if not isinstance(item, dict) or not item.get("source_id"):
                continue
            profiles.append(
                {
                    "source_id": item["source_id"],
                    "provenance_type": item.get("provenance_type", "registry_metadata"),
                    "text_representation": item.get("text_representation", "metadata_only"),
                    "word_count": int(item.get("word_count", 0) or 0),
                    "retrieval_ready": bool(item.get("retrieval_ready", False)),
                }
            )
        return profiles
