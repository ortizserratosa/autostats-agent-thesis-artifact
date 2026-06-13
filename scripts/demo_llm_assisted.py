#!/usr/bin/env python
"""Run an optional LLM-assisted report draft over deterministic artifacts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.scientific_writer import ScientificWriterAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.config import get_settings
from autostats_agent.llm.base import LLMConfigurationError, client_from_env
from autostats_agent.orchestration.graph import run_synthetic_workflow


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["ollama", "anthropic", "gemini"], default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["deterministic", "llm_assisted", "llm_review"], default="llm_assisted")
    parser.add_argument("--skip-workflow", action="store_true", help="Reuse existing synthetic report artifacts if present.")
    args = parser.parse_args()

    settings = get_settings()
    if args.skip_workflow and (settings.reports_dir / "synthetic_demo_metrics.json").exists():
        metrics = json.loads((settings.reports_dir / "synthetic_demo_metrics.json").read_text(encoding="utf-8"))
        validator_report = json.loads((settings.reports_dir / "synthetic_demo_validator_report.json").read_text(encoding="utf-8"))
    else:
        result = run_synthetic_workflow()
        metrics = result["metrics"]
        validator_report = result["validator_report"]

    client = None
    metadata_error = None
    requested_model = args.model
    if args.mode != "deterministic":
        try:
            client = client_from_env(args.provider, args.model)
            requested_model = getattr(client, "model", args.model)
        except LLMConfigurationError as exc:
            metadata_error = str(exc)

    writer = ScientificWriterAgent()
    draft, metadata = writer.draft(
        recommendation=metrics["recommendation"],
        source_ids=metrics["rag"]["source_ids"],
        diagnostics=metrics["diagnostics"],
        validator_report=validator_report,
        generation_mode=args.mode,
        client=client,
    )
    if metadata_error:
        metadata["error"] = metadata_error
        metadata["available"] = False
        metadata["provider"] = args.provider
        metadata["requested_model"] = requested_model
        metadata["used_model"] = None
        metadata["model"] = None
        metadata["fallback_used"] = True
        metadata["fallback_reason"] = metadata_error
        metadata.setdefault("fallback_model", None)

    review = ValidatorAgent().review_report_claims(
        draft,
        retrieved_source_ids=metrics["rag"]["source_ids"],
        validator_approved=validator_report.get("approved", False),
    )
    metadata["unsupported_claims_detected"] = review["unsupported_claims_detected"]

    run_id = _run_id(args.provider, metadata.get("requested_model") or args.model or metadata.get("used_model") or "default")
    draft_path = settings.reports_dir / f"{run_id}_draft.md"
    metadata_path = settings.reports_dir / f"{run_id}_metadata.json"
    review_path = settings.reports_dir / f"{run_id}_validator_review.json"
    draft_path.write_text(draft, encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    review_path.write_text(json.dumps(review, indent=2, sort_keys=True), encoding="utf-8")

    print(f"llm_draft: {draft_path}")
    print(f"llm_metadata: {metadata_path}")
    print(f"llm_validator_review: {review_path}")
    if metadata.get("available") is False:
        print("LLM provider unavailable or unconfigured; deterministic draft written. Use --mode deterministic or configure provider credentials.")
    return 0


def _run_id(provider: str, model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower() or "default"
    return f"llm_assisted_demo_{provider}_{slug}"


if __name__ == "__main__":
    raise SystemExit(main())
