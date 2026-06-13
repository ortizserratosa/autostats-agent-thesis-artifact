"""Curated ingestion entry points for open and official sources."""

from __future__ import annotations

from dataclasses import dataclass

from autostats_agent.contracts import SourceRecord
from autostats_agent.evidence.source_policy import evaluate_source_policy
from autostats_agent.evidence.source_registry import SourceRegistry
from autostats_agent.ingest import build_index


@dataclass(frozen=True)
class IngestionPlanItem:
    source_id: str
    title: str
    ingestion_status: str
    ingestion_method: str | None
    local_path: str | None
    action: str
    policy_allowed: bool
    policy_reason: str


def plan_ingestion(source_id: str | None = None) -> list[IngestionPlanItem]:
    registry = SourceRegistry()
    sources = [registry.get(source_id)] if source_id else registry.ingestible_sources()
    return [_plan_item(source) for source in sources if source is not None]


def ingest_curated_sources(source_id: str | None = None, dry_run: bool = False) -> dict:
    plan = plan_ingestion(source_id)
    if dry_run:
        return {
            "dry_run": True,
            "planned": [item.__dict__ for item in plan],
            "index_rebuilt": False,
        }
    chunks = build_index()
    return {
        "dry_run": False,
        "planned": [item.__dict__ for item in plan],
        "indexed_chunks": len(chunks),
        "index_rebuilt": True,
    }


def _plan_item(source: SourceRecord) -> IngestionPlanItem:
    policy = evaluate_source_policy(source)
    if source.ingestion_status in {"ingested_text", "ingested_local_excerpt"}:
        action = "read_local_text" if policy.text_ingestion_allowed else "policy_blocked"
    elif source.ingestion_status in {"official_docs_pending_ingestion", "open_access_pending_ingestion"}:
        action = "metadata_only_until_curated_local_text_is_added" if policy.text_ingestion_allowed else "policy_blocked"
    else:
        action = "skip"
    return IngestionPlanItem(
        source_id=source.source_id,
        title=source.title,
        ingestion_status=source.ingestion_status,
        ingestion_method=source.ingestion_method,
        local_path=source.local_path,
        action=action,
        policy_allowed=policy.text_ingestion_allowed,
        policy_reason=policy.reason,
    )
