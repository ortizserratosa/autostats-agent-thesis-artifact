#!/usr/bin/env python
"""Run the end-to-end dataset/provider/backend audit matrix."""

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


DATASETS = [
    {
        "dataset_id": "clean_energy",
        "path": "data/demo/clean_energy_regression.csv",
        "target": "monthly_energy_kwh",
        "question": "Compare linear and nonlinear regression models for monthly energy use, report diagnostics, and generate 90 percent prediction intervals.",
        "expected_behavior": "Mostly linear regression where OLS/Ridge/ElasticNet are plausible.",
    },
    {
        "dataset_id": "nonlinear_claims",
        "path": "data/demo/nonlinear_claims_regression.csv",
        "target": "annual_claim_cost",
        "question": "Recommend a predictive workflow for annual insurance claim cost, compare linear and nonlinear models, and explain prediction intervals.",
        "expected_behavior": "Nonlinear regression where tree or gradient boosting challengers should be discussed.",
    },
    {
        "dataset_id": "messy_education",
        "path": "data/demo/messy_education_regression.csv",
        "target": "final_exam_score",
        "question": "Recommend a model for final exam score with 90 percent prediction intervals. Prefer an R workflow if it is defensible.",
        "expected_behavior": "Messy mixed-type dataset with missingness, ID/time columns, and high-cardinality categoricals.",
    },
]

CONFIGS = [
    {"config_id": "A_chroma_ollama", "llm_provider": "ollama", "retrieval_backend": "chroma", "role": "recommended_product_path"},
    {"config_id": "B_chroma_anthropic", "llm_provider": "anthropic", "retrieval_backend": "chroma", "role": "hosted_provider_comparison"},
    {"config_id": "C_jsonl_ollama", "llm_provider": "ollama", "retrieval_backend": "jsonl", "role": "fallback_control"},
    {"config_id": "D_jsonl_anthropic", "llm_provider": "anthropic", "retrieval_backend": "jsonl", "role": "optional_fallback_control"},
]

MATRIX_JSON = "end_to_end_workflow_matrix.json"
PARTIAL_MATRIX_JSON = "end_to_end_workflow_matrix.partial.json"
MATRIX_MD = "end_to_end_workflow_matrix.md"
QUALITY_MD = "final_answer_quality_review.md"
PROVIDER_FAILURE_STATUSES = {
    "key_missing",
    "provider_timeout",
    "provider_http_error",
    "provider_network_error",
    "provider_unexpected_error",
}


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir).expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)
    _ensure_demo_datasets_exist()

    selected_datasets = select_datasets(args.datasets)
    selected_configs = select_configs(
        config_ids=args.configs,
        providers=args.providers,
        retrieval_backends=args.retrieval_backends,
    )
    rows: list[dict[str, Any]] = []
    total_rows = len(selected_datasets) * len(selected_configs)

    if total_rows == 0:
        print("No matrix rows matched the selected filters.", flush=True)

    try:
        row_number = 0
        for dataset in selected_datasets:
            for config in selected_configs:
                row_number += 1
                print(
                    f"[{row_number}/{total_rows}] dataset={dataset['dataset_id']} provider={config['llm_provider']} retrieval_backend={config['retrieval_backend']}",
                    flush=True,
                )
                row = _run_matrix_cell(
                    dataset,
                    config,
                    reports_dir=reports_dir,
                    target_coverage=args.target_coverage,
                    provider_timeout_seconds=args.provider_timeout_seconds,
                    advisor_model=args.advisor_model,
                    writer_model=args.writer_model,
                )
                rows.append(row)
                partial_payload = build_matrix_payload(
                    selected_datasets=selected_datasets,
                    selected_configs=selected_configs,
                    rows=rows,
                    total_rows=total_rows,
                    provider_timeout_seconds=args.provider_timeout_seconds,
                    advisor_model=args.advisor_model,
                    writer_model=args.writer_model,
                    run_complete=False,
                )
                write_partial_matrix_payload(reports_dir, partial_payload)
                result_label, status_label = row_result_labels(row)
                print(
                    f"[{row_number}/{total_rows}] result={result_label} status={status_label} elapsed_seconds={_fmt_seconds(row.get('latency_seconds'))}",
                    flush=True,
                )
    except KeyboardInterrupt:
        partial_payload = build_matrix_payload(
            selected_datasets=selected_datasets,
            selected_configs=selected_configs,
            rows=rows,
            total_rows=total_rows,
            provider_timeout_seconds=args.provider_timeout_seconds,
            advisor_model=args.advisor_model,
            writer_model=args.writer_model,
            run_complete=False,
        )
        partial_path = write_partial_matrix_payload(reports_dir, partial_payload)
        print(f"Interrupted. Partial matrix written to {partial_path}", flush=True)
        return 130

    payload = build_matrix_payload(
        selected_datasets=selected_datasets,
        selected_configs=selected_configs,
        rows=rows,
        total_rows=total_rows,
        provider_timeout_seconds=args.provider_timeout_seconds,
        advisor_model=args.advisor_model,
        writer_model=args.writer_model,
        run_complete=True,
    )
    partial_path = write_partial_matrix_payload(reports_dir, payload)
    write_matrix_outputs(reports_dir, payload)
    print(partial_path, flush=True)
    print(reports_dir / MATRIX_JSON, flush=True)
    print(reports_dir / MATRIX_MD, flush=True)
    print(reports_dir / QUALITY_MD, flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default=str(get_settings().reports_dir))
    parser.add_argument("--target-coverage", type=float, default=get_settings().default_target_coverage)
    parser.add_argument("--datasets", nargs="*", choices=[item["dataset_id"] for item in DATASETS])
    parser.add_argument("--configs", nargs="*", choices=[item["config_id"] for item in CONFIGS])
    parser.add_argument("--providers", nargs="*", choices=sorted({item["llm_provider"] for item in CONFIGS}))
    parser.add_argument(
        "--retrieval-backends",
        nargs="*",
        choices=sorted({item["retrieval_backend"] for item in CONFIGS}),
    )
    parser.add_argument("--provider-timeout-seconds", type=float, default=None)
    parser.add_argument("--advisor-model", default=DEFAULT_ADVISOR_MODEL)
    parser.add_argument("--writer-model", default=DEFAULT_WRITER_MODEL)
    return parser


def select_datasets(dataset_ids: list[str] | None = None) -> list[dict[str, Any]]:
    selected_ids = set(dataset_ids or [])
    return [item for item in DATASETS if not selected_ids or item["dataset_id"] in selected_ids]


def select_configs(
    *,
    config_ids: list[str] | None = None,
    providers: list[str] | None = None,
    retrieval_backends: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected_config_ids = set(config_ids or [])
    selected_providers = set(providers or [])
    selected_backends = set(retrieval_backends or [])
    return [
        item
        for item in CONFIGS
        if (not selected_config_ids or item["config_id"] in selected_config_ids)
        and (not selected_providers or item["llm_provider"] in selected_providers)
        and (not selected_backends or item["retrieval_backend"] in selected_backends)
    ]


def build_matrix_payload(
    *,
    selected_datasets: list[dict[str, Any]],
    selected_configs: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    total_rows: int,
    provider_timeout_seconds: float | None,
    advisor_model: str = DEFAULT_ADVISOR_MODEL,
    writer_model: str = DEFAULT_WRITER_MODEL,
    run_complete: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "default_ollama_model": resolve_ollama_model(),
        "default_advisor_model": advisor_model,
        "default_writer_model": writer_model,
        "anthropic_available": bool(os.getenv("ANTHROPIC_API_KEY")),
        "provider_timeout_seconds": provider_timeout_seconds,
        "run_complete": run_complete,
        "row_count_completed": len(rows),
        "row_count_total": total_rows,
        "datasets": selected_datasets,
        "configs": selected_configs,
        "rows": rows,
    }


def write_partial_matrix_payload(reports_dir: Path, payload: dict[str, Any]) -> Path:
    path = reports_dir / PARTIAL_MATRIX_JSON
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_matrix_outputs(reports_dir: Path, payload: dict[str, Any]) -> None:
    (reports_dir / MATRIX_JSON).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (reports_dir / MATRIX_MD).write_text(render_matrix_markdown(payload), encoding="utf-8")
    (reports_dir / QUALITY_MD).write_text(render_quality_review(payload.get("rows", [])), encoding="utf-8")


def row_result_labels(row: dict[str, Any]) -> tuple[str, str]:
    if row.get("status") == "error":
        return "failure", str(row.get("status") or "error")
    final_answer_source = row.get("final_answer_source")
    if final_answer_source in {"workflow_not_ready", "llm_failed_validation"}:
        return "failure", str(final_answer_source)
    status_label = row.get("provider_status") or final_answer_source or row.get("status") or "unknown"
    if status_label in PROVIDER_FAILURE_STATUSES:
        return "failure", str(status_label)
    return "success", str(status_label)


def _run_matrix_cell(
    dataset: dict[str, Any],
    config: dict[str, Any],
    *,
    reports_dir: Path,
    target_coverage: float,
    provider_timeout_seconds: float | None,
    advisor_model: str,
    writer_model: str,
) -> dict[str, Any]:
    run_dir = reports_dir / "end_to_end_runs" / dataset["dataset_id"] / config["config_id"]
    started = time.perf_counter()
    try:
        result = run_user_workflow(
            request=dataset["question"],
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
            dataset=dataset,
            config=config,
            run_dir=run_dir,
            elapsed_seconds=elapsed,
        )
    except Exception as exc:  # pragma: no cover - safety for long-running audit command
        elapsed = time.perf_counter() - started
        row = _error_row(dataset, config, run_dir=run_dir, elapsed_seconds=elapsed, error=exc)
    return row


def summarize_workflow_result(
    result: dict[str, Any],
    *,
    dataset: dict[str, Any],
    config: dict[str, Any],
    run_dir: Path,
    elapsed_seconds: float,
) -> dict[str, Any]:
    diagnostics = result.get("diagnostics") or {}
    flattened_diagnostics = _flatten_diagnostics(diagnostics)
    recommendation = result.get("model_recommendation") or {}
    intent_profile = result.get("user_intent_profile") or recommendation.get("user_intent_profile") or {}
    decision = result.get("recommendation_decision") or recommendation.get("recommendation_decision") or {}
    final_metadata = result.get("final_answer_metadata") or {}
    provider_status = _provider_status_from_metadata(final_metadata)
    provider_failure = provider_status in PROVIDER_FAILURE_STATUSES
    retrieval_metadata = diagnostics.get("retrieval_backend") or {}
    selected_model = diagnostics.get("recommendation")
    selected_metrics = _selected_metrics(diagnostics, selected_model)
    validator_report = result.get("validator_report") or {}
    warnings = _collect_warnings(validator_report, flattened_diagnostics)
    token_usage = final_metadata.get("token_usage")
    provider_unavailable = provider_status == "key_missing"
    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_path": dataset["path"],
        "target": dataset["target"],
        "expected_behavior": dataset.get("expected_behavior"),
        "config_id": config["config_id"],
        "config_role": config.get("role"),
        "status": "completed",
        "workflow_ready": bool(result.get("workflow_ready")),
        "selected_executor_model": selected_model,
        "selected_executor_reason": diagnostics.get("recommendation_reason"),
        "model_advisor_primary_family": recommendation.get("primary_model_family"),
        "advisor_recommended_model": decision.get("advisor_recommended_model"),
        "intent_compact_style_label": intent_profile.get("compact_style_label"),
        "intent_extraction_method": final_metadata.get("intent_extraction_method") or intent_profile.get("extraction_method"),
        "recommendation_decision_method": final_metadata.get("recommendation_decision_method") or decision.get("decision_method"),
        "recommended_methods": recommendation.get("primary_methods", []),
        "test_rmse": _number_or_none(selected_metrics.get("test_rmse")),
        "test_r2": _number_or_none(selected_metrics.get("test_r2")),
        "target_coverage": _number_or_none(selected_metrics.get("target_coverage")),
        "empirical_conformal_coverage": _number_or_none(selected_metrics.get("empirical_coverage")),
        "average_interval_width": _number_or_none(selected_metrics.get("average_interval_width")),
        "retrieval_backend_requested": retrieval_metadata.get("requested_backend", config["retrieval_backend"]),
        "retrieval_backend_used": retrieval_metadata.get("used_backend"),
        "retrieval_fallback_used": bool(retrieval_metadata.get("fallback_used", False)),
        "retrieval_fallback_reason": retrieval_metadata.get("fallback_reason"),
        "llm_provider_requested": config["llm_provider"],
        "llm_provider_used": final_metadata.get("provider") or config["llm_provider"],
        "advisor_provider_requested": final_metadata.get("advisor_provider_requested"),
        "advisor_provider_used": final_metadata.get("advisor_provider_used"),
        "advisor_model_requested": final_metadata.get("advisor_model_requested"),
        "advisor_model_used": final_metadata.get("advisor_model_used"),
        "writer_provider_requested": final_metadata.get("writer_provider_requested") or config["llm_provider"],
        "writer_provider_used": final_metadata.get("writer_provider_used") or final_metadata.get("provider") or config["llm_provider"],
        "writer_model_requested": final_metadata.get("writer_model_requested"),
        "writer_model_used": final_metadata.get("writer_model_used"),
        "provider_status": provider_status,
        "provider_failure": provider_failure,
        "provider_failure_reason": final_metadata.get("error") or final_metadata.get("fallback_reason"),
        "provider_http_status": final_metadata.get("status_code"),
        "llm_model_requested": final_metadata.get("requested_model") or _requested_model_for(config["llm_provider"]),
        "llm_model_used": final_metadata.get("used_model"),
        "final_answer_source": final_metadata.get("final_answer_source"),
        "answer_validation_status": final_metadata.get("answer_validation_status"),
        "repair_loop_used": bool(final_metadata.get("llm_repair_loop_used", False)),
        "llm_attempt_count": int(final_metadata.get("llm_attempt_count", 0) or 0),
        "latency_seconds": round(float(elapsed_seconds), 3),
        "answer_latency_seconds": _number_or_none(final_metadata.get("latency_seconds")),
        "provider_duration_seconds": _number_or_none(final_metadata.get("provider_duration_seconds")),
        "token_usage": token_usage,
        "token_usage_unavailable_reason": final_metadata.get("token_usage_unavailable_reason"),
        "cost_usd": final_metadata.get("cost_usd"),
        "cost_unavailable_reason": final_metadata.get("cost_unavailable_reason"),
        "warnings": warnings,
        "provider_unavailable": provider_unavailable,
        "provider_setup_instruction": _provider_setup_instruction(config["llm_provider"]) if provider_unavailable else None,
        "provider_follow_up_instruction": _provider_follow_up_instruction(provider_status, config["llm_provider"]),
        "artifact_paths": _relative_artifact_paths(result.get("paths", {})),
        "run_dir": _project_relative(run_dir),
        "quality_review": review_answer_quality(result),
    }


def review_answer_quality(result: dict[str, Any]) -> dict[str, Any]:
    final_metadata = result.get("final_answer_metadata") or {}
    answer_path = (result.get("paths") or {}).get("final_natural_language_answer")
    answer = Path(answer_path).read_text(encoding="utf-8") if answer_path and Path(answer_path).exists() else ""
    lower = answer.lower()
    checks = {
        "direct_first_paragraph": bool(answer.strip()) and not lower.strip().startswith("#"),
        "explains_model_choice": any(marker in lower for marker in ["why", "because", "rationale", "recommend"]),
        "mentions_software": any(marker in lower for marker in ["python", "scikit", " r ", "tidymodels", "glmnet"]),
        "mentions_intervals": any(marker in lower for marker in ["interval", "coverage", "conformal"]),
        "mentions_evidence": any(marker in lower for marker in ["source", "evidence", "grounded"]),
        "avoids_raw_codes": not any(marker in lower for marker in ["workflow_not_ready", "clarification_required"]),
        "validated_answer": final_metadata.get("final_answer_source") == "llm_validated",
    }
    weak_wording: list[str] = []
    improved_wording: list[str] = []
    if not checks["validated_answer"]:
        weak_wording.append(answer.strip().splitlines()[0] if answer.strip() else "No validated natural-language answer was produced.")
        improved_wording.append("A validated answer should start with the model recommendation and explicitly state why no provider-backed answer is available.")
    elif not checks["mentions_evidence"]:
        weak_wording.append("The answer does not clearly name the evidence base used for the recommendation.")
        improved_wording.append("Evidence used: the recommendation is grounded in the listed source IDs and the downloadable evidence report.")
    if not checks["mentions_software"]:
        weak_wording.append("The answer does not make the implementation path clear enough.")
        improved_wording.append("Use the R workflow with tidymodels/glmnet, or the Python workflow with scikit-learn/MAPIE, depending on the user's preference.")
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "weak_wording_examples": weak_wording,
        "improved_wording_examples": improved_wording,
    }


def render_matrix_markdown(payload: dict[str, Any]) -> str:
    rows = payload.get("rows", [])
    lines = [
        "# End-to-End Workflow Matrix",
        "",
        f"Generated at: `{payload.get('generated_at')}`.",
        f"Default Ollama model: `{payload.get('default_ollama_model')}`.",
        f"Default advisor model: `{payload.get('default_advisor_model')}`.",
        f"Default writer model: `{payload.get('default_writer_model')}`.",
        f"Anthropic available: `{payload.get('anthropic_available')}`.",
        f"Provider timeout seconds: `{payload.get('provider_timeout_seconds')}`.",
        f"Rows completed: `{payload.get('row_count_completed')}` / `{payload.get('row_count_total')}`.",
        "",
        "## Summary Table",
        "",
        "| Dataset | Config | Provider | Retrieval | Workflow | Provider status | Executor | Advisor | Intent | RMSE | R2 | Coverage | Width | Answer | Latency |",
        "|---|---|---|---|---|---|---:|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row.get('dataset_id')} | {row.get('config_id')} | {row.get('llm_provider_requested') or 'n/a'} | {row.get('retrieval_backend_used') or row.get('retrieval_backend_requested') or 'n/a'} | "
            f"{row.get('status') or 'n/a'} | {row.get('provider_status') or 'n/a'} | {row.get('selected_executor_model') or 'n/a'} | "
            f"{row.get('advisor_recommended_model') or row.get('model_advisor_primary_family') or 'n/a'} | {row.get('intent_compact_style_label') or 'n/a'} | {_fmt(row.get('test_rmse'))} | {_fmt(row.get('test_r2'))} | "
            f"{_fmt(row.get('empirical_conformal_coverage'))} | {_fmt(row.get('average_interval_width'))} | "
            f"{row.get('final_answer_source') or row.get('status')} | {_fmt(row.get('latency_seconds'))} |"
        )
    lines.extend(
        [
            "",
            "## Provider And Backend Findings",
            "",
            _provider_backend_findings(rows),
            "",
            "## Failure Modes",
            "",
            *_failure_mode_lines(rows),
            "",
            "## Recommendation",
            "",
            "- Product path: Chroma retrieval plus Ollama `gemma3:12b` when local Ollama is available.",
            "- Fallback path: JSONL lexical retrieval for retrieval reliability; deterministic final prose remains test/internal only.",
            "- Hosted comparison: Anthropic rows now report key-missing, timeout, HTTP, network, and unexpected provider failures separately from workflow execution so provider issues do not look like statistical workflow failures.",
            "",
        ]
    )
    return "\n".join(lines)


def render_quality_review(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Final Answer Quality Review",
        "",
        "This review combines the generated answer metadata with concrete wording checks for directness, grounding, intervals, software guidance, and raw-code hiding.",
        "",
        "| Dataset | Config | Provider status | Answer source | Passed | Main notes |",
        "|---|---|---|---|---:|---|",
    ]
    for row in rows:
        quality = row.get("quality_review", {})
        failed = [name for name, ok in (quality.get("checks") or {}).items() if not ok]
        if row.get("provider_status") in PROVIDER_FAILURE_STATUSES:
            note = f"External provider failure: {row.get('provider_status')}. Executor metrics remain valid when present."
        else:
            note = "All checks passed." if not failed else "Needs attention: " + ", ".join(failed)
        lines.append(
            f"| {row.get('dataset_id')} | {row.get('config_id')} | {row.get('provider_status') or 'n/a'} | {row.get('final_answer_source')} | {quality.get('passed')} | {note} |"
        )
    lines.extend(["", "## Wording Examples", ""])
    for row in rows:
        quality = row.get("quality_review", {})
        weak = quality.get("weak_wording_examples") or []
        improved = quality.get("improved_wording_examples") or []
        if not weak and not improved:
            continue
        lines.append(f"### {row.get('dataset_id')} / {row.get('config_id')}")
        for item in weak:
            lines.append(f"- Weak: {item}")
        for item in improved:
            lines.append(f"- Improved: {item}")
        lines.append("")
    if len(lines) <= 8:
        lines.append("No weak wording examples were detected by the review checks.")
    return "\n".join(lines)


def _ensure_demo_datasets_exist() -> None:
    missing = [ROOT / item["path"] for item in DATASETS if not (ROOT / item["path"]).exists()]
    if not missing:
        return
    from scripts.generate_demo_datasets import main as generate_demo_datasets

    generate_demo_datasets()


def _error_row(dataset: dict[str, Any], config: dict[str, Any], *, run_dir: Path, elapsed_seconds: float, error: Exception) -> dict[str, Any]:
    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_path": dataset["path"],
        "target": dataset["target"],
        "config_id": config["config_id"],
        "status": "error",
        "provider_status": "provider_unexpected_error" if config["llm_provider"] == "anthropic" else None,
        "error": _safe_error_text(error),
        "latency_seconds": round(float(elapsed_seconds), 3),
        "run_dir": _project_relative(run_dir),
    }


def _selected_metrics(diagnostics: dict[str, Any], selected_model: str | None) -> dict[str, Any]:
    models = diagnostics.get("models") or {}
    if selected_model and isinstance(models, dict) and isinstance(models.get(selected_model), dict):
        return models[selected_model]
    return {}


def _flatten_diagnostics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    flattened = dict(diagnostics.get("diagnostics") or {})
    for key, value in diagnostics.items():
        flattened.setdefault(key, value)
    return flattened


def _collect_warnings(validator_report: dict[str, Any], diagnostics: dict[str, Any]) -> list[str]:
    warnings = list(validator_report.get("non_blocking_warnings") or [])
    if diagnostics.get("high_missingness_columns"):
        warnings.append(f"High-missingness columns: {', '.join(diagnostics['high_missingness_columns'])}.")
    if diagnostics.get("high_cardinality_categorical_columns"):
        warnings.append(f"High-cardinality categorical columns: {', '.join(diagnostics['high_cardinality_categorical_columns'])}.")
    return _dedupe(warnings)


def _relative_artifact_paths(paths: dict[str, Any]) -> dict[str, str]:
    return {key: _project_relative(Path(value)) for key, value in paths.items() if value}


def _project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _requested_model_for(provider: str) -> str | None:
    if provider == "ollama":
        return resolve_ollama_model()
    if provider == "anthropic":
        return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    return None


def _provider_setup_instruction(provider: str) -> str | None:
    if provider == "anthropic":
        return "Set ANTHROPIC_API_KEY and rerun this matrix cell."
    if provider == "ollama":
        return "Start Ollama and make sure the configured local model is pulled."
    return None


def _provider_follow_up_instruction(provider_status: str | None, provider: str) -> str | None:
    if provider_status == "key_missing":
        return _provider_setup_instruction(provider)
    if provider_status == "provider_timeout":
        return "Retry the filtered provider rows with a short matrix timeout or increase --provider-timeout-seconds if the hosted provider is slow."
    if provider_status == "provider_http_error":
        return "Inspect the hosted provider account, quota, and model availability, then rerun only the affected provider rows."
    if provider_status == "provider_network_error":
        return "Retry the affected provider rows after the network issue clears; executor metrics already reflect the local workflow outcome."
    if provider_status == "provider_unexpected_error":
        return "Inspect the provider adapter logs or rerun the filtered rows after confirming provider connectivity."
    return None


def _provider_status_from_metadata(final_metadata: dict[str, Any]) -> str | None:
    explicit = str(final_metadata.get("provider_status") or "").strip()
    if explicit:
        return explicit
    final_answer_source = str(final_metadata.get("final_answer_source") or "").strip()
    if final_answer_source in PROVIDER_FAILURE_STATUSES:
        return final_answer_source
    if final_answer_source == "provider_unavailable":
        return "key_missing"
    if final_answer_source == "llm_validated":
        return "provider_success"
    return None


def _provider_backend_findings(rows: list[dict[str, Any]]) -> str:
    completed = [row for row in rows if row.get("status") == "completed"]
    validated = [row for row in completed if row.get("final_answer_source") == "llm_validated"]
    provider_success = [row for row in completed if row.get("provider_status") == "provider_success"]
    unavailable = [row for row in completed if row.get("provider_status") == "key_missing"]
    timeouts = [row for row in completed if row.get("provider_status") == "provider_timeout"]
    http_errors = [row for row in completed if row.get("provider_status") == "provider_http_error"]
    network_errors = [row for row in completed if row.get("provider_status") == "provider_network_error"]
    unexpected_errors = [row for row in completed if row.get("provider_status") == "provider_unexpected_error"]
    fallbacks = [row for row in completed if row.get("retrieval_fallback_used")]
    return " ".join(
        [
            f"Validated LLM answers: {len(validated)} / {len(completed)} completed rows.",
            f"Provider-success rows: {len(provider_success)}.",
            f"Key-missing rows: {len(unavailable)}.",
            f"Timeout rows: {len(timeouts)}.",
            f"HTTP-error rows: {len(http_errors)}.",
            f"Network-error rows: {len(network_errors)}.",
            f"Unexpected-provider-error rows: {len(unexpected_errors)}.",
            f"Retrieval fallback rows: {len(fallbacks)}.",
            "Latency and answer quality should be interpreted per dataset because executor fitting dominates some cells while provider calls dominate others.",
        ]
    )


def _failure_mode_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    for row in rows:
        if row.get("status") == "error":
            lines.append(f"- `{row.get('dataset_id')}/{row.get('config_id')}` errored: {row.get('error')}.")
        elif row.get("provider_status") in PROVIDER_FAILURE_STATUSES:
            follow_up = row.get("provider_follow_up_instruction")
            suffix = f" {follow_up}" if follow_up else ""
            lines.append(
                f"- `{row.get('dataset_id')}/{row.get('config_id')}`: external provider failure `{row.get('provider_status')}`. "
                "Executor and advisor metrics remain valid when present; only final answer generation failed."
                f"{suffix}"
            )
        elif row.get("final_answer_source") == "llm_failed_validation":
            lines.append(
                f"- `{row.get('dataset_id')}/{row.get('config_id')}`: provider responded, but the generated answer failed validator review and was not presented as a final recommendation."
            )
        elif row.get("retrieval_fallback_used"):
            lines.append(f"- `{row.get('dataset_id')}/{row.get('config_id')}`: retrieval fallback used because {row.get('retrieval_fallback_reason')}.")
    return lines or ["- No matrix-level failure modes were recorded."]


def _safe_error_text(error: Exception) -> str:
    text = f"{type(error).__name__}: {error}".strip()
    for env_name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        secret = os.getenv(env_name)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


def _fmt_seconds(value: Any) -> str:
    number = _number_or_none(value)
    return "n/a" if number is None else f"{number:.3f}s"


def _number_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any) -> str:
    number = _number_or_none(value)
    return "n/a" if number is None else f"{number:.3f}"


def _dedupe(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
