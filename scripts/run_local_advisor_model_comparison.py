#!/usr/bin/env python
"""Compare heuristic/current advisor behavior with the local DeepSeek advisor."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.user_intent import DEFAULT_ADVISOR_MODEL
from autostats_agent.config import get_settings
from scripts.demo_user_workflow import DEFAULT_WRITER_MODEL, run_user_workflow


REPORT_JSON = "local_advisor_model_comparison.json"
REPORT_MD = "local_advisor_model_comparison.md"
RUNS_DIR = "local_advisor_model_comparison_runs"

DEFAULT_REQUEST = "I care about predictive performance, but I do not want a black-box model unless the gain is substantial. Give me a robust workflow with 90 percent prediction intervals."
DEFAULT_DATASET = "data/real/california_housing.csv"
DEFAULT_TARGET = "med_house_value_100k"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default=str(get_settings().reports_dir))
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--request", default=DEFAULT_REQUEST)
    parser.add_argument("--writer-provider", choices=["deterministic", "ollama", "anthropic", "gemini"], default="ollama")
    parser.add_argument("--retrieval-backend", choices=["auto", "chroma", "jsonl"], default=get_settings().default_retrieval_backend)
    parser.add_argument("--advisor-model", default=DEFAULT_ADVISOR_MODEL)
    parser.add_argument("--writer-model", default=DEFAULT_WRITER_MODEL)
    parser.add_argument("--provider-timeout-seconds", type=float, default=None)
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir).expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        run_comparison_cell("heuristic_current", "deterministic", None, args=args, reports_dir=reports_dir),
        run_comparison_cell("deepseek_local", "ollama", args.advisor_model, args=args, reports_dir=reports_dir),
    ]
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "target": args.target,
        "request": args.request,
        "writer_provider": args.writer_provider,
        "writer_model": args.writer_model,
        "rows": rows,
        "summary": summarize(rows),
    }
    (reports_dir / REPORT_JSON).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (reports_dir / REPORT_MD).write_text(render_markdown(payload), encoding="utf-8")
    print(reports_dir / REPORT_JSON)
    print(reports_dir / REPORT_MD)
    return 0


def run_comparison_cell(
    comparison_id: str,
    advisor_provider: str,
    advisor_model: str | None,
    *,
    args: argparse.Namespace,
    reports_dir: Path,
) -> dict[str, Any]:
    run_dir = reports_dir / RUNS_DIR / comparison_id
    started = time.perf_counter()
    result = run_user_workflow(
        request=args.request,
        dataset_path=str(ROOT / args.dataset),
        target=args.target,
        llm_provider=args.writer_provider,
        retrieval_backend=args.retrieval_backend,
        advisor_provider=advisor_provider,
        advisor_model=advisor_model,
        writer_model=args.writer_model,
        provider_timeout_seconds=args.provider_timeout_seconds,
        reports_dir=run_dir,
    )
    elapsed = round(time.perf_counter() - started, 3)
    intent = result.get("user_intent_profile") or {}
    decision = result.get("recommendation_decision") or {}
    final_metadata = result.get("final_answer_metadata") or {}
    return {
        "comparison_id": comparison_id,
        "advisor_provider": advisor_provider,
        "advisor_model": advisor_model,
        "intent_extraction_method": final_metadata.get("intent_extraction_method") or intent.get("extraction_method"),
        "recommendation_decision_method": final_metadata.get("recommendation_decision_method") or decision.get("decision_method"),
        "executor_selected_model": (result.get("diagnostics") or {}).get("recommendation"),
        "advisor_recommended_model": decision.get("advisor_recommended_model"),
        "intent_profile": intent,
        "decision_trade_offs": decision.get("trade_offs", []),
        "final_answer_source": final_metadata.get("final_answer_source"),
        "answer_validation_status": final_metadata.get("answer_validation_status"),
        "repair_loop_used": bool(final_metadata.get("llm_repair_loop_used", False)),
        "latency_seconds": elapsed,
        "advisor_latency_seconds": final_metadata.get("advisor_metadata", {}).get("recommendation_decision_latency_seconds"),
        "evidence_ids": decision.get("rag_evidence_used_for_recommendation", []),
        "run_dir": _project_relative(run_dir),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "validated_answers": sum(1 for row in rows if row.get("final_answer_source") == "llm_validated"),
        "repair_loop_rows": sum(1 for row in rows if row.get("repair_loop_used")),
        "recommendations": {row["comparison_id"]: row.get("advisor_recommended_model") for row in rows},
        "intent_methods": {row["comparison_id"]: row.get("intent_extraction_method") for row in rows},
        "decision_methods": {row["comparison_id"]: row.get("recommendation_decision_method") for row in rows},
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Local Advisor Model Comparison",
        "",
        f"Generated at: `{payload.get('generated_at')}`.",
        f"Dataset: `{payload.get('dataset')}`.",
        f"Target: `{payload.get('target')}`.",
        f"Writer: `{payload.get('writer_provider')}` / `{payload.get('writer_model')}`.",
        "",
        "| Comparison | Advisor | Intent method | Decision method | Executor | Advisor recommendation | Answer | Repair | Latency |",
        "|---|---|---|---|---|---|---|---:|---:|",
    ]
    for row in payload.get("rows", []):
        advisor = f"{row.get('advisor_provider')} / {row.get('advisor_model') or 'heuristic'}"
        lines.append(
            "| "
            f"{row.get('comparison_id')} | {advisor} | {row.get('intent_extraction_method')} | {row.get('recommendation_decision_method')} | "
            f"{row.get('executor_selected_model')} | {row.get('advisor_recommended_model')} | {row.get('final_answer_source')} | "
            f"{row.get('repair_loop_used')} | {row.get('latency_seconds')} |"
        )
    lines.extend(["", "## Summary", "", json.dumps(payload.get("summary", {}), indent=2, sort_keys=True)])
    return "\n".join(lines)


def _project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
