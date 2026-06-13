#!/usr/bin/env python
"""Inspect model/software documentation coverage for ModelAdvisor."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.evidence.source_registry import SourceRegistry


MAPPING_PATH = ROOT / "data" / "model_knowledge" / "source_to_model_family_map.yaml"
JSON_REPORT_PATH = ROOT / "reports" / "model_documentation_coverage.json"
MD_REPORT_PATH = ROOT / "reports" / "model_documentation_coverage.md"


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency fallback is tested elsewhere
        raise RuntimeError("PyYAML is required to inspect model documentation coverage.") from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid mapping file: {path}")
    return payload


def _profile_map(registry: SourceRegistry) -> dict[str, dict[str, Any]]:
    return {str(profile["source_id"]): profile for profile in registry._provenance_profiles()}


def _source_payload(registry: SourceRegistry, source_id: str, profiles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    source = registry.get(source_id)
    profile = profiles.get(source_id, {})
    return {
        "source_id": source_id,
        "registered": source is not None,
        "title": source.title if source else "",
        "software_ecosystem": source.software_ecosystem if source else "unknown",
        "ingestion_status": source.ingestion_status if source else "missing",
        "text_representation": profile.get("text_representation", "metadata_only"),
        "provenance_type": profile.get("provenance_type", "registry_metadata"),
        "retrieval_ready": bool(profile.get("retrieval_ready", False)),
        "word_count": int(profile.get("word_count", 0) or 0),
    }


def build_coverage_report() -> dict[str, Any]:
    registry = SourceRegistry()
    mapping = _load_yaml(MAPPING_PATH)
    families = mapping.get("families", {})
    mapped_sources = mapping.get("sources", {})
    profiles = _profile_map(registry)

    sources_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    software_counter: Counter[str] = Counter()
    ecosystem_counter: Counter[str] = Counter()
    source_rule_counter: Counter[str] = Counter()

    for source_id, item in mapped_sources.items():
        if not isinstance(item, dict):
            continue
        payload = _source_payload(registry, source_id, profiles)
        for software_id in item.get("software_ids", []) or []:
            software_counter[str(software_id)] += 1
        for rule_id in item.get("supports_rules", []) or []:
            source_rule_counter[str(rule_id)] += 1
        if payload["registered"]:
            ecosystem_counter[str(payload["software_ecosystem"])] += 1
        for family in item.get("model_families", []) or []:
            sources_by_family[str(family)].append(payload)

    family_reports: dict[str, dict[str, Any]] = {}
    for family_id, family in families.items():
        family_sources = sorted(sources_by_family.get(family_id, []), key=lambda item: item["source_id"])
        registered = [item for item in family_sources if item["registered"]]
        text_grounded = [
            item
            for item in registered
            if item["text_representation"] in {"full_text", "derived_excerpt", "local_excerpt", "summary_note"}
        ]
        substantial = [item for item in registered if item["retrieval_ready"]]
        ecosystems = sorted({item["software_ecosystem"] for item in registered})
        required = set(family.get("required_ecosystems", []) or [])
        ecosystem_gaps = sorted(required - set(ecosystems) - ({"python_r"} if "python_r" in ecosystems else set()))
        family_reports[family_id] = {
            "label": family.get("label", family_id),
            "tier": int(family.get("tier", 2)),
            "source_count": len(registered),
            "source_ids": [item["source_id"] for item in registered],
            "text_grounded_source_ids": [item["source_id"] for item in text_grounded],
            "substantial_source_ids": [item["source_id"] for item in substantial],
            "ecosystems": ecosystems,
            "required_ecosystems": sorted(required),
            "ecosystem_gaps": ecosystem_gaps,
            "covered": bool(registered),
            "has_text_grounded_evidence": bool(text_grounded),
            "has_substantial_evidence": bool(substantial),
        }

    registry_summary = registry.summary()
    tier1 = {key: value for key, value in family_reports.items() if value["tier"] == 1}
    tier2 = {key: value for key, value in family_reports.items() if value["tier"] == 2}
    payload = {
        "mapping_path": str(MAPPING_PATH),
        "reports": {
            "json": str(JSON_REPORT_PATH),
            "markdown": str(MD_REPORT_PATH),
        },
        "registry_counts": {
            "registered_source_count": registry_summary["total_sources"],
            "status_counts": registry_summary["status_counts"],
            "ecosystem_counts": registry_summary["ecosystem_counts"],
            "text_representation_counts": registry_summary["text_representation_counts"],
            "provenance_type_counts": registry_summary["provenance_type_counts"],
        },
        "full_text_source_count": registry_summary["text_representation_counts"].get("full_text", 0),
        "summary_note_count": registry_summary["text_representation_counts"].get("summary_note", 0),
        "metadata_only_count": registry_summary["text_representation_counts"].get("metadata_only", 0),
        "policy_blocked_count": registry_summary["provenance_type_counts"].get("policy_blocked", 0),
        "tier1": {
            "family_count": len(tier1),
            "covered_count": sum(1 for item in tier1.values() if item["covered"]),
            "text_grounded_count": sum(1 for item in tier1.values() if item["has_text_grounded_evidence"]),
            "substantial_count": sum(1 for item in tier1.values() if item["has_substantial_evidence"]),
            "missing_families": [key for key, item in tier1.items() if not item["covered"]],
            "missing_text_grounded_families": [key for key, item in tier1.items() if not item["has_text_grounded_evidence"]],
            "families": tier1,
        },
        "tier2": {
            "family_count": len(tier2),
            "registered_count": sum(1 for item in tier2.values() if item["covered"]),
            "text_grounded_count": sum(1 for item in tier2.values() if item["has_text_grounded_evidence"]),
            "missing_families": [key for key, item in tier2.items() if not item["covered"]],
            "families": tier2,
        },
        "software": {
            "covered_software_ids": sorted(software_counter),
            "covered_software_count": len(software_counter),
            "sources_per_software_id": dict(sorted(software_counter.items())),
            "sources_per_software_ecosystem": dict(sorted(ecosystem_counter.items())),
        },
        "sources_per_model_family": {
            family_id: len(items) for family_id, items in sorted(sources_by_family.items())
        },
        "support_rule_counts": dict(sorted(source_rule_counter.items())),
        "limitations": [
            "Coverage artifacts do not make AutoStats-Agent a full AutoML system.",
            "Tier 2 families are registered for cautious/future recommendations, not strong default recommendations.",
            "Copyrighted books remain metadata-only unless lawful open text or user-provided excerpts are available.",
            "Passage-level grounding depends on the latest ingestion build report.",
        ],
        "next_recommended_milestone": "Citation-faithfulness evaluation and executable non-regression demos",
    }
    return payload


def _write_reports(payload: dict[str, Any]) -> None:
    JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    MD_REPORT_PATH.write_text(_markdown_report(payload), encoding="utf-8")


def _markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Model Documentation Coverage",
        "",
        f"Registered sources: {payload['registry_counts']['registered_source_count']}",
        f"Full-text sources: {payload['full_text_source_count']}",
        f"Summary-note sources: {payload['summary_note_count']}",
        f"Metadata-only sources: {payload['metadata_only_count']}",
        f"Policy-blocked sources: {payload['policy_blocked_count']}",
        "",
        "## Tier 1 Coverage",
        "",
        f"Covered families: {payload['tier1']['covered_count']} / {payload['tier1']['family_count']}",
        f"Text-grounded families: {payload['tier1']['text_grounded_count']} / {payload['tier1']['family_count']}",
        f"Substantial families: {payload['tier1']['substantial_count']} / {payload['tier1']['family_count']}",
        "",
    ]
    for family_id, item in payload["tier1"]["families"].items():
        status = "covered" if item["covered"] else "missing"
        text_status = "text" if item["has_text_grounded_evidence"] else "metadata-only"
        lines.append(f"- `{family_id}`: {status}, {text_status}, sources={item['source_count']}, ecosystems={', '.join(item['ecosystems']) or 'none'}")
    lines.extend(["", "## Tier 2 Coverage", ""])
    lines.append(f"Registered families: {payload['tier2']['registered_count']} / {payload['tier2']['family_count']}")
    lines.append(f"Text-grounded families: {payload['tier2']['text_grounded_count']} / {payload['tier2']['family_count']}")
    lines.append("")
    for family_id, item in payload["tier2"]["families"].items():
        status = "registered" if item["covered"] else "missing"
        text_status = "text" if item["has_text_grounded_evidence"] else "metadata-only"
        lines.append(f"- `{family_id}`: {status}, {text_status}, sources={item['source_count']}")
    lines.extend(
        [
            "",
            "## Software Coverage",
            "",
            f"Software IDs covered: {payload['software']['covered_software_count']}",
            "",
        ]
    )
    for ecosystem, count in payload["software"]["sources_per_software_ecosystem"].items():
        lines.append(f"- `{ecosystem}`: {count} mapped sources")
    lines.extend(["", "## Limitations", ""])
    for limitation in payload["limitations"]:
        lines.append(f"- {limitation}")
    lines.extend(["", f"Next recommended milestone: {payload['next_recommended_milestone']}", ""])
    return "\n".join(lines)


def main() -> int:
    payload = build_coverage_report()
    _write_reports(payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1 if payload["tier1"]["missing_families"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
