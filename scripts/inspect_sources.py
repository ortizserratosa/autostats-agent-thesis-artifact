#!/usr/bin/env python
"""Inspect source registry coverage and ingestion status."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.evidence.source_registry import SourceRegistry
from autostats_agent.evidence.source_policy import evaluate_source_policy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    parser.add_argument("--status", help="List sources with a specific ingestion status.")
    parser.add_argument("--policy-check", action="store_true", help="Summarize lawful text-ingestion policy decisions.")
    args = parser.parse_args()

    registry = SourceRegistry()
    if args.policy_check:
        decisions = [evaluate_source_policy(source) for source in registry.sources]
        payload = {
            "allowed_text_ingestion": sum(1 for item in decisions if item.text_ingestion_allowed),
            "metadata_or_blocked": sum(1 for item in decisions if not item.text_ingestion_allowed),
            "blocked_or_metadata_ids": [
                item.source_id
                for item in decisions
                if not item.text_ingestion_allowed and item.recommended_status in {"metadata_only", "skipped_copyright"}
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.status:
        for source in registry.sources_by_status(args.status):
            print(f"{source.source_id:36s} {source.software_ecosystem:10s} {source.title}")
        return 0

    summary = registry.summary()
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    print(f"total_sources: {summary['total_sources']}")
    print(f"status_counts: {summary['status_counts']}")
    print(f"ecosystem_counts: {summary['ecosystem_counts']}")
    print(f"ingested_text_source_ids: {summary['ingested_text_source_ids']}")
    if summary["validation_errors"]:
        print("validation_errors:")
        for error in summary["validation_errors"]:
            print(f"- {error}")
    return 1 if summary["validation_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
