#!/usr/bin/env python
"""Run real public dataset case studies for thesis evaluation."""

from __future__ import annotations

import argparse
import json
import os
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
from autostats_agent.llm.ollama_client import resolve_ollama_model
from scripts.demo_user_workflow import DEFAULT_WRITER_MODEL, run_user_workflow
from scripts.prepare_real_datasets import REAL_DIR, prepare_bike_sharing_day, prepare_california_housing, render_readme
from scripts.run_end_to_end_workflow_matrix import (
    CONFIGS,
    PROVIDER_FAILURE_STATUSES,
    row_result_labels,
    select_configs,
    summarize_workflow_result,
)


CASE_STUDIES_JSON = "real_dataset_case_studies.json"
CASE_STUDIES_MD = "real_dataset_case_studies.md"
PARTIAL_CASE_STUDIES_JSON = "real_dataset_case_studies.partial.json"
REAL_METADATA_PATH = ROOT / "data" / "real" / "datasets_metadata.json"
REAL_RUNS_DIR_NAME = "real_dataset_runs"


QUESTION_BY_DATASET = {
    "california_housing": "Use supervised tabular regression to predict med_house_value_100k from the available predictors. Compare linear and nonlinear regression models, report diagnostics, and generate 90 percent prediction intervals.",
    "bike_sharing_day": "Use supervised tabular regression to predict total_rentals from weather and categorical context fields. Compare linear and nonlinear regression models and explain 90 percent prediction intervals.",
}


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    reports_dir = Path(args.reports_dir).expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)
    datasets = load_real_dataset_metadata()
    selected_datasets = select_real_datasets(datasets, args.datasets)
    selected_configs = select_configs(
        config_ids=args.configs,
        providers=args.providers,
        retrieval_backends=args.retrieval_backends,
    )

    rows: list[dict[str, Any]] = []
    total_rows = len(selected_datasets) * len(selected_configs)
    if total_rows == 0:
        print("No real dataset case-study rows matched the selected filters.", flush=True)

    try:
        row_number = 0
        for dataset in selected_datasets:
            for config in selected_configs:
                row_number += 1
                print(
                    f"[{row_number}/{total_rows}] dataset={dataset['dataset_id']} provider={config['llm_provider']} retrieval_backend={config['retrieval_backend']}",
                    flush=True,
                )
                row = run_real_case_study_cell(
                    dataset,
                    config,
                    reports_dir=reports_dir,
                    target_coverage=args.target_coverage,
                    provider_timeout_seconds=args.provider_timeout_seconds,
                    advisor_model=args.advisor_model,
                    writer_model=args.writer_model,
                )
                rows.append(row)
                payload = build_real_case_studies_payload(
                    datasets=selected_datasets,
                    configs=selected_configs,
                    rows=rows,
                    total_rows=total_rows,
                    provider_timeout_seconds=args.provider_timeout_seconds,
                    advisor_model=args.advisor_model,
                    writer_model=args.writer_model,
                    run_complete=False,
                )
                write_partial_payload(reports_dir, payload)
                result_label, status_label = row_result_labels(row)
                print(
                    f"[{row_number}/{total_rows}] result={result_label} status={status_label} elapsed_seconds={_fmt_seconds(row.get('latency_seconds'))}",
                    flush=True,
                )
    except KeyboardInterrupt:
        payload = build_real_case_studies_payload(
            datasets=selected_datasets,
            configs=selected_configs,
            rows=rows,
            total_rows=total_rows,
            provider_timeout_seconds=args.provider_timeout_seconds,
            advisor_model=args.advisor_model,
            writer_model=args.writer_model,
            run_complete=False,
        )
        partial_path = write_partial_payload(reports_dir, payload)
        print(f"Interrupted. Partial real case-study matrix written to {partial_path}", flush=True)
        return 130

    payload = build_real_case_studies_payload(
        datasets=selected_datasets,
        configs=selected_configs,
        rows=rows,
        total_rows=total_rows,
        provider_timeout_seconds=args.provider_timeout_seconds,
        advisor_model=args.advisor_model,
        writer_model=args.writer_model,
        run_complete=True,
    )
    write_partial_payload(reports_dir, payload)
    write_case_study_outputs(reports_dir, payload)
    print(reports_dir / CASE_STUDIES_JSON, flush=True)
    print(reports_dir / CASE_STUDIES_MD, flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    dataset_choices = [item["dataset_id"] for item in load_real_dataset_metadata(prepare_if_missing=False)]
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default=str(get_settings().reports_dir))
    parser.add_argument("--target-coverage", type=float, default=get_settings().default_target_coverage)
    parser.add_argument("--datasets", nargs="*", choices=dataset_choices)
    parser.add_argument("--configs", nargs="*", choices=[item["config_id"] for item in CONFIGS])
    parser.add_argument("--providers", nargs="*", choices=sorted({item["llm_provider"] for item in CONFIGS}))
    parser.add_argument("--retrieval-backends", nargs="*", choices=sorted({item["retrieval_backend"] for item in CONFIGS}))
    parser.add_argument("--provider-timeout-seconds", type=float, default=None)
    parser.add_argument("--advisor-model", default=DEFAULT_ADVISOR_MODEL)
    parser.add_argument("--writer-model", default=DEFAULT_WRITER_MODEL)
    return parser


def load_real_dataset_metadata(*, prepare_if_missing: bool = True) -> list[dict[str, Any]]:
    if not REAL_METADATA_PATH.exists() and prepare_if_missing:
        REAL_DIR.mkdir(parents=True, exist_ok=True)
        metadata = [prepare_california_housing(REAL_DIR), prepare_bike_sharing_day(REAL_DIR)]
        REAL_METADATA_PATH.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        (REAL_DIR / "README.md").write_text(render_readme(metadata), encoding="utf-8")
    if not REAL_METADATA_PATH.exists():
        return []
    return json.loads(REAL_METADATA_PATH.read_text(encoding="utf-8"))


def select_real_datasets(datasets: list[dict[str, Any]], dataset_ids: list[str] | None = None) -> list[dict[str, Any]]:
    selected_ids = set(dataset_ids or [])
    return [item for item in datasets if not selected_ids or item["dataset_id"] in selected_ids]


def build_real_case_studies_payload(
    *,
    datasets: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    total_rows: int,
    provider_timeout_seconds: float | None,
    advisor_model: str = DEFAULT_ADVISOR_MODEL,
    writer_model: str = DEFAULT_WRITER_MODEL,
    run_complete: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "default_ollama_model": resolve_ollama_model(),
        "default_advisor_model": advisor_model,
        "default_writer_model": writer_model,
        "anthropic_available": bool(os.getenv("ANTHROPIC_API_KEY")),
        "provider_timeout_seconds": provider_timeout_seconds,
        "run_complete": run_complete,
        "row_count_completed": len(rows),
        "row_count_total": total_rows,
        "datasets": datasets,
        "configs": configs,
        "rows": rows,
    }


def run_real_case_study_cell(
    dataset: dict[str, Any],
    config: dict[str, Any],
    *,
    reports_dir: Path,
    target_coverage: float,
    provider_timeout_seconds: float | None,
    advisor_model: str,
    writer_model: str,
) -> dict[str, Any]:
    run_dir = reports_dir / REAL_RUNS_DIR_NAME / dataset["dataset_id"] / config["config_id"]
    started = time.perf_counter()
    try:
        result = run_user_workflow(
            request=dataset_question(dataset),
            dataset_path=str(ROOT / dataset["path"]),
            target=dataset["target"],
            llm_provider=config["llm_provider"],
            retrieval_backend=config["retrieval_backend"],
            advisor_model=advisor_model,
            writer_model=writer_model,
            target_coverage=target_coverage,
            provider_timeout_seconds=provider_timeout_seconds,
            reports_dir=run_dir,
        )
        elapsed = time.perf_counter() - started
        row = summarize_workflow_result(
            result,
            dataset={
                "dataset_id": dataset["dataset_id"],
                "path": dataset["path"],
                "target": dataset["target"],
                "expected_behavior": "; ".join(dataset.get("expected_modeling_challenges", [])),
            },
            config=config,
            run_dir=run_dir,
            elapsed_seconds=elapsed,
        )
        row.update(
            {
                "dataset_source": dataset.get("source"),
                "dataset_source_url": dataset.get("source_url"),
                "dataset_license_or_usage_note": dataset.get("license_or_usage_note"),
                "dataset_rows": dataset.get("rows"),
                "dataset_columns": dataset.get("columns"),
                "dataset_feature_types": dataset.get("feature_types", {}),
                "user_question": dataset_question(dataset),
                "evidence_source_ids": _row_evidence_source_ids(result),
                "qualitative_assessment": qualitative_assessment(row),
            }
        )
        return row
    except Exception as exc:  # pragma: no cover - safety for long-running audit command
        elapsed = time.perf_counter() - started
        return {
            "dataset_id": dataset["dataset_id"],
            "dataset_path": dataset["path"],
            "target": dataset["target"],
            "config_id": config["config_id"],
            "config_role": config.get("role"),
            "status": "error",
            "provider_status": "provider_unexpected_error" if config["llm_provider"] == "anthropic" else None,
            "error": _safe_error_text(exc),
            "latency_seconds": round(float(elapsed), 3),
            "run_dir": _project_relative(run_dir),
            "dataset_source": dataset.get("source"),
            "dataset_source_url": dataset.get("source_url"),
            "dataset_license_or_usage_note": dataset.get("license_or_usage_note"),
            "user_question": dataset_question(dataset),
            "qualitative_assessment": "The case-study cell failed before a validated workflow summary could be written.",
        }


def dataset_question(dataset: dict[str, Any]) -> str:
    return QUESTION_BY_DATASET.get(
        dataset["dataset_id"],
        f"Recommend a predictive regression workflow for `{dataset['target']}`, compare linear and nonlinear models, and explain prediction intervals.",
    )


def qualitative_assessment(row: dict[str, Any]) -> str:
    if row.get("provider_status") in PROVIDER_FAILURE_STATUSES:
        return "Executor metrics are retained, but no validated provider-backed final answer was produced for this provider/backend cell."
    if row.get("final_answer_source") == "llm_validated":
        return "Validated answer produced; interpret predictive metrics with the recorded diagnostics and caveats."
    if row.get("status") == "error":
        return "The workflow errored before a complete case-study assessment could be produced."
    return "Structured artifacts were produced, but the final answer path requires review before thesis use."


def write_partial_payload(reports_dir: Path, payload: dict[str, Any]) -> Path:
    path = reports_dir / PARTIAL_CASE_STUDIES_JSON
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_case_study_outputs(reports_dir: Path, payload: dict[str, Any]) -> None:
    (reports_dir / CASE_STUDIES_JSON).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (reports_dir / CASE_STUDIES_MD).write_text(render_case_studies_markdown(payload), encoding="utf-8")


def render_case_studies_markdown(payload: dict[str, Any]) -> str:
    rows = payload.get("rows", [])
    lines = [
        "# Real Dataset Case Studies",
        "",
        f"Generated at: `{payload.get('generated_at')}`.",
        f"Rows completed: `{payload.get('row_count_completed')}` / `{payload.get('row_count_total')}`.",
        f"Default Ollama model: `{payload.get('default_ollama_model')}`.",
        f"Default advisor model: `{payload.get('default_advisor_model')}`.",
        f"Default writer model: `{payload.get('default_writer_model')}`.",
        f"Anthropic available: `{payload.get('anthropic_available')}`.",
        f"Provider timeout seconds: `{payload.get('provider_timeout_seconds')}`.",
        "",
        "## Dataset Summaries",
        "",
    ]
    for dataset in payload.get("datasets", []):
        lines.extend(
            [
                f"### {dataset.get('dataset_id')}",
                "",
                f"- Source: {dataset.get('source')}",
                f"- Source URL: {dataset.get('source_url')}",
                f"- License / usage note: {dataset.get('license_or_usage_note')}",
                f"- Target: `{dataset.get('target')}`",
                f"- Rows / columns: `{dataset.get('rows')}` / `{dataset.get('columns')}`",
                f"- Why useful: {dataset.get('usefulness')}",
                "",
            ]
        )
    lines.extend(
        [
            "## Configuration Table",
            "",
            "| Dataset | Config | Provider | Backend | Provider status | Answer | Repair | Latency |",
            "|---|---|---|---|---|---|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            f"{row.get('dataset_id')} | {row.get('config_id')} | {row.get('llm_provider_requested')} | "
            f"{row.get('retrieval_backend_used') or row.get('retrieval_backend_requested')} | {row.get('provider_status') or 'n/a'} | "
            f"{row.get('final_answer_source') or row.get('status')} | {row.get('repair_loop_used')} | {_fmt(row.get('latency_seconds'))} |"
        )
    lines.extend(
        [
            "",
            "## Predictive Results",
            "",
            "| Dataset | Config | Executor | Advisor family | RMSE | R2 | Coverage | Width | Warnings |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        warnings = "; ".join(row.get("warnings") or []) or "none"
        lines.append(
            "| "
            f"{row.get('dataset_id')} | {row.get('config_id')} | {row.get('selected_executor_model') or 'n/a'} | "
            f"{row.get('model_advisor_primary_family') or 'n/a'} | {_fmt(row.get('test_rmse'))} | {_fmt(row.get('test_r2'))} | "
            f"{_fmt(row.get('empirical_conformal_coverage'))} | {_fmt(row.get('average_interval_width'))} | {warnings} |"
        )
    lines.extend(
        [
            "",
            "## Provider Comparison",
            "",
            provider_comparison(rows),
            "",
            "## Retrieval Backend Comparison",
            "",
            retrieval_comparison(rows),
            "",
            "## Qualitative Answer Review",
            "",
        ]
    )
    for row in rows:
        lines.append(f"- `{row.get('dataset_id')}` / `{row.get('config_id')}`: {row.get('qualitative_assessment')}")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The real datasets improve external validity but do not make the benchmark exhaustive.",
            "- Bike Sharing is treated as random-split regression, not as a forecasting benchmark.",
            "- California Housing contains a capped target and spatial structure that the MVP handles only as ordinary numeric predictors.",
            "- Provider failures are reported as provider/runtime outcomes, not as executor failures.",
            "",
            "## Thesis Implications",
            "",
            "- These case studies test whether the same Validator-gated workflow remains usable outside synthetic fixtures.",
            "- Chroma remains the product retrieval path; JSONL remains a fallback/control comparison.",
            "- The advisor-vs-executor distinction should be discussed whenever the deterministic executor selects a nonlinear model but ModelAdvisor remains conservative.",
            "",
        ]
    )
    return "\n".join(lines)


def provider_comparison(rows: list[dict[str, Any]]) -> str:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        provider = row.get("llm_provider_requested") or "unknown"
        status = row.get("provider_status") or "unknown"
        counts.setdefault(provider, {})
        counts[provider][status] = counts[provider].get(status, 0) + 1
    return " ".join(
        f"`{provider}`: " + ", ".join(f"{status}={count}" for status, count in sorted(status_counts.items())) + "."
        for provider, status_counts in sorted(counts.items())
    ) or "No provider rows were available."


def retrieval_comparison(rows: list[dict[str, Any]]) -> str:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        backend = row.get("retrieval_backend_used") or row.get("retrieval_backend_requested") or "unknown"
        fallback_key = "fallback" if row.get("retrieval_fallback_used") else "direct"
        counts.setdefault(backend, {})
        counts[backend][fallback_key] = counts[backend].get(fallback_key, 0) + 1
    return " ".join(
        f"`{backend}`: " + ", ".join(f"{status}={count}" for status, count in sorted(status_counts.items())) + "."
        for backend, status_counts in sorted(counts.items())
    ) or "No retrieval rows were available."


def _row_evidence_source_ids(result: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    evidence = result.get("evidence") or {}
    recommendation = result.get("model_recommendation") or {}
    ids.extend(evidence.get("source_ids") or [])
    ids.extend(recommendation.get("evidence_source_ids") or [])
    for key in ["python_workflow", "r_workflow"]:
        ids.extend((recommendation.get(key) or {}).get("evidence_source_ids") or [])
    return _dedupe(ids)


def _dedupe(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _safe_error_text(exc: Exception) -> str:
    text = str(exc)
    for key_name in ["ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]:
        value = os.getenv(key_name)
        if value:
            text = text.replace(value, f"<{key_name}>")
    return text[:500]


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _fmt_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


if __name__ == "__main__":
    raise SystemExit(main())
