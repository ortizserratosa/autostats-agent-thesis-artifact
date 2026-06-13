#!/usr/bin/env python
"""Run natural-language intent checks on the real regression datasets."""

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
from scripts.run_real_dataset_case_studies import load_real_dataset_metadata, select_real_datasets


REPORT_JSON = "natural_language_intent_checks.json"
REPORT_MD = "natural_language_intent_checks.md"
RUNS_DIR = "natural_language_intent_runs"

REQUESTS = [
    {
        "request_id": "performance_first",
        "request": "I want the most accurate model for predicting the target with 90 percent prediction intervals. Interpretability is secondary.",
        "expected": {
            "performance_priority": "high",
            "uncertainty_priority": "high",
            "advisor_allows_empirical_winner": True,
        },
    },
    {
        "request_id": "interpretability_first_r",
        "request": "I need an explainable model that I can present to a non-technical manager. I prefer R and need 90 percent prediction intervals.",
        "expected": {
            "interpretability_priority": "high",
            "software_preference": "r",
            "audience": "nontechnical",
            "regularized_or_interpretable": True,
        },
    },
    {
        "request_id": "balanced_conservative",
        "request": "I care about predictive performance, but I do not want a black-box model unless the gain is substantial. Give me a robust workflow with prediction intervals.",
        "expected": {
            "performance_priority": "high",
            "robustness_priority": "high",
            "negative_preference_contains": "black",
            "tradeoffs_present": True,
        },
    },
    {
        "request_id": "conservative_statistical",
        "request": "Give me a conservative statistical workflow for this dataset. Avoid overclaiming and focus on a defensible model recommendation.",
        "expected": {
            "robustness_priority": "high",
            "risk_tolerance": "low",
            "tradeoffs_present": True,
        },
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default=str(get_settings().reports_dir))
    parser.add_argument("--datasets", nargs="*", choices=[item["dataset_id"] for item in load_real_dataset_metadata(prepare_if_missing=False)])
    parser.add_argument("--llm-provider", choices=["deterministic", "ollama", "anthropic", "gemini"], default="ollama")
    parser.add_argument("--retrieval-backend", choices=["auto", "chroma", "jsonl"], default=get_settings().default_retrieval_backend)
    parser.add_argument("--advisor-model", default=DEFAULT_ADVISOR_MODEL)
    parser.add_argument("--writer-model", default=DEFAULT_WRITER_MODEL)
    parser.add_argument("--target-coverage", type=float, default=get_settings().default_target_coverage)
    parser.add_argument("--provider-timeout-seconds", type=float, default=None)
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir).expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)
    datasets = select_real_datasets(load_real_dataset_metadata(), args.datasets)
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        for request_case in REQUESTS:
            rows.append(
                run_intent_check_cell(
                    dataset,
                    request_case,
                    reports_dir=reports_dir,
                    llm_provider=args.llm_provider,
                    retrieval_backend=args.retrieval_backend,
                    advisor_model=args.advisor_model,
                    writer_model=args.writer_model,
                    target_coverage=args.target_coverage,
                    provider_timeout_seconds=args.provider_timeout_seconds,
                )
            )
    payload = build_payload(rows, args=args)
    (reports_dir / REPORT_JSON).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (reports_dir / REPORT_MD).write_text(render_markdown(payload), encoding="utf-8")
    print(reports_dir / REPORT_JSON)
    print(reports_dir / REPORT_MD)
    return 0 if all(row.get("matched_expectation") for row in rows) else 1


def run_intent_check_cell(
    dataset: dict[str, Any],
    request_case: dict[str, Any],
    *,
    reports_dir: Path,
    llm_provider: str,
    retrieval_backend: str,
    advisor_model: str,
    writer_model: str,
    target_coverage: float,
    provider_timeout_seconds: float | None,
) -> dict[str, Any]:
    run_dir = reports_dir / RUNS_DIR / dataset["dataset_id"] / request_case["request_id"]
    started = time.perf_counter()
    result = run_user_workflow(
        request=request_case["request"],
        dataset_path=str(ROOT / dataset["path"]),
        target=dataset["target"],
        llm_provider=llm_provider,
        retrieval_backend=retrieval_backend,
        advisor_model=advisor_model,
        writer_model=writer_model,
        target_coverage=target_coverage,
        provider_timeout_seconds=provider_timeout_seconds,
        reports_dir=run_dir,
    )
    elapsed = round(time.perf_counter() - started, 3)
    intent = result.get("user_intent_profile") or {}
    decision = result.get("recommendation_decision") or {}
    final_metadata = result.get("final_answer_metadata") or {}
    row = {
        "dataset_id": dataset["dataset_id"],
        "target": dataset["target"],
        "request_id": request_case["request_id"],
        "request": request_case["request"],
        "parsed_user_intent_profile": intent,
        "executor_selected_model": (result.get("diagnostics") or {}).get("recommendation"),
        "recommendation_decision": decision,
        "final_answer_source": final_metadata.get("final_answer_source"),
        "answer_validation_status": final_metadata.get("answer_validation_status"),
        "evidence_ids": decision.get("rag_evidence_used_for_recommendation") or (result.get("evidence") or {}).get("source_ids", []),
        "latency_seconds": elapsed,
        "run_dir": _project_relative(run_dir),
        "expected": request_case["expected"],
    }
    row["matched_expectation"], row["notes"] = evaluate_expectation(row)
    return row


def evaluate_expectation(row: dict[str, Any]) -> tuple[bool, list[str]]:
    intent = row.get("parsed_user_intent_profile") or {}
    decision = row.get("recommendation_decision") or {}
    expected = row.get("expected") or {}
    notes: list[str] = []
    for key in ["performance_priority", "interpretability_priority", "robustness_priority", "uncertainty_priority", "software_preference", "audience", "risk_tolerance"]:
        if key in expected and intent.get(key) != expected[key]:
            notes.append(f"{key}: expected {expected[key]}, observed {intent.get(key)}")
    if expected.get("negative_preference_contains"):
        needle = str(expected["negative_preference_contains"]).lower()
        if not any(needle in str(item).lower() for item in intent.get("negative_preferences", [])):
            notes.append(f"negative_preferences did not contain {needle!r}")
    if expected.get("tradeoffs_present") and not decision.get("trade_offs"):
        notes.append("RecommendationDecision did not include trade-offs.")
    if expected.get("regularized_or_interpretable"):
        advisor = str(decision.get("advisor_recommended_model") or "").lower()
        if not any(marker in advisor for marker in ["regularized", "ridge", "lasso", "linear"]):
            notes.append(f"advisor_recommended_model was not interpretable/regularized: {advisor}")
    if expected.get("advisor_allows_empirical_winner"):
        if not decision.get("advisor_recommended_model"):
            notes.append("advisor_recommended_model was missing.")
    if not row.get("evidence_ids"):
        notes.append("No evidence IDs were recorded.")
    return not notes, notes or ["Expectation matched."]


def build_payload(rows: list[dict[str, Any]], *, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "llm_provider": args.llm_provider,
        "retrieval_backend": args.retrieval_backend,
        "advisor_model": args.advisor_model,
        "writer_model": args.writer_model,
        "row_count": len(rows),
        "matched_rows": sum(1 for row in rows if row.get("matched_expectation")),
        "rows": rows,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Natural-Language Intent Checks",
        "",
        f"Generated at: `{payload.get('generated_at')}`.",
        f"Advisor model: `{payload.get('advisor_model')}`.",
        f"Writer model: `{payload.get('writer_model')}`.",
        f"Rows matched: `{payload.get('matched_rows')}` / `{payload.get('row_count')}`.",
        "",
        "| Dataset | Request | Executor | Advisor | Intent Style | Answer | Matched | Notes |",
        "|---|---|---|---|---|---|---:|---|",
    ]
    for row in payload.get("rows", []):
        intent = row.get("parsed_user_intent_profile") or {}
        decision = row.get("recommendation_decision") or {}
        lines.append(
            "| "
            f"{row.get('dataset_id')} | {row.get('request_id')} | {row.get('executor_selected_model')} | "
            f"{decision.get('advisor_recommended_model')} | {intent.get('compact_style_label')} | "
            f"{row.get('final_answer_source')} | {row.get('matched_expectation')} | {'; '.join(row.get('notes', []))} |"
        )
    return "\n".join(lines)


def _project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
