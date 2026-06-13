#!/usr/bin/env python
"""Deterministic citation and evidence-faithfulness checks for workflow artifacts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


REPORT_JSON = "citation_faithfulness_report.json"
REPORT_MD = "citation_faithfulness_report.md"
DEFAULT_MATRIX_PATHS = [
    ROOT / "reports" / "end_to_end_workflow_matrix.json",
    ROOT / "reports" / "real_dataset_case_studies.json",
]
SOURCE_REGISTRY_PATH = ROOT / "data" / "rag_sources" / "source_registry.yaml"
OVERCLAIM_PATTERNS = {
    "guaranteed": re.compile(r"\bguaranteed?\b|\bguarantees?\b", re.IGNORECASE),
    "proves": re.compile(r"\bproves?\b|\bproved\b", re.IGNORECASE),
    "optimal": re.compile(r"\boptimal\b", re.IGNORECASE),
    "always": re.compile(r"\balways\b", re.IGNORECASE),
    "unbiased": re.compile(r"\bunbiased\b", re.IGNORECASE),
    "causal": re.compile(r"\bcausal\b|\bcauses?\b", re.IGNORECASE),
    "best_model": re.compile(r"\bbest model\b", re.IGNORECASE),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--matrix-paths", nargs="*", default=[str(path) for path in DEFAULT_MATRIX_PATHS])
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir).expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = evaluate_faithfulness([Path(path).expanduser() for path in args.matrix_paths])
    (reports_dir / REPORT_JSON).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (reports_dir / REPORT_MD).write_text(render_markdown(payload), encoding="utf-8")
    print(reports_dir / REPORT_JSON)
    print(reports_dir / REPORT_MD)
    return 0 if payload["overall_status"] in {"pass", "warning"} else 1


def evaluate_faithfulness(matrix_paths: list[Path]) -> dict[str, Any]:
    registry_ids = load_registry_source_ids()
    checked_artifacts: list[str] = []
    passed_checks: list[str] = []
    failed_checks: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    unsupported_claims: list[dict[str, Any]] = []
    metric_mismatches: list[dict[str, Any]] = []
    missing_evidence: list[dict[str, Any]] = []
    caveat_failures: list[dict[str, Any]] = []
    provider_backend_transparency: list[dict[str, Any]] = []
    architecture_failures: list[dict[str, Any]] = []

    rows = list(load_rows(matrix_paths, checked_artifacts))
    if not rows:
        warnings.append({"check": "artifact_discovery", "message": "No matrix or case-study rows were available."})

    for row in rows:
        row_label = f"{row.get('dataset_id')} / {row.get('config_id')}"
        paths = artifact_paths(row)
        checked_artifacts.extend(str(path) for path in paths.values() if path.exists())
        loaded = load_artifacts(paths)
        evidence_ids = collect_evidence_ids(loaded, row)
        cited_ids = collect_cited_source_ids(loaded, registry_ids)

        missing_cited = sorted(cited_ids - evidence_ids - registry_ids)
        if missing_cited:
            missing_evidence.append({"row": row_label, "missing_source_ids": missing_cited})
        else:
            passed_checks.append(f"{row_label}: cited evidence IDs are known")

        missing_registry = sorted((evidence_ids | cited_ids) - registry_ids)
        if missing_registry:
            warnings.append(
                {
                    "row": row_label,
                    "check": "registry_existence",
                    "message": "Some evidence IDs appear in artifacts but are not registered.",
                    "source_ids": missing_registry,
                }
            )

        metric_mismatches.extend(check_metric_consistency(row, loaded, row_label))
        caveat_failures.extend(check_required_caveats(loaded, row_label))
        unsupported_claims.extend(check_unsupported_claims(loaded, row_label))
        architecture_failures.extend(check_advisor_writer_architecture(loaded, row_label))
        provider_backend_transparency.append(check_provider_backend_transparency(row, loaded, row_label))

    failed_checks.extend({"check": "missing_evidence", **item} for item in missing_evidence)
    failed_checks.extend({"check": "metric_mismatch", **item} for item in metric_mismatches)
    failed_checks.extend({"check": "caveat_failure", **item} for item in caveat_failures)
    failed_checks.extend({"check": "unsupported_claim", **item} for item in unsupported_claims)
    failed_checks.extend({"check": "advisor_writer_architecture", **item} for item in architecture_failures)
    transparency_failures = [item for item in provider_backend_transparency if not item.get("passed")]
    failed_checks.extend({"check": "provider_backend_transparency", **item} for item in transparency_failures)

    if failed_checks:
        overall_status = "fail"
    elif warnings:
        overall_status = "warning"
    else:
        overall_status = "pass"

    return {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checked_artifacts": sorted(set(checked_artifacts)),
        "passed_checks": sorted(set(passed_checks)),
        "failed_checks": failed_checks,
        "warnings": warnings,
        "unsupported_claims": unsupported_claims,
        "metric_mismatches": metric_mismatches,
        "missing_evidence": missing_evidence,
        "caveat_failures": caveat_failures,
        "architecture_failures": architecture_failures,
        "provider_backend_transparency": provider_backend_transparency,
        "overall_status": overall_status,
    }


def load_rows(matrix_paths: list[Path], checked_artifacts: list[str]):
    for path in matrix_paths:
        path = path if path.is_absolute() else ROOT / path
        if not path.exists():
            continue
        checked_artifacts.append(str(_project_relative(path)))
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            yield row


def artifact_paths(row: dict[str, Any]) -> dict[str, Path]:
    paths = {}
    for key, value in (row.get("artifact_paths") or {}).items():
        path = Path(value)
        paths[key] = path if path.is_absolute() else ROOT / path
    run_dir = row.get("run_dir")
    if run_dir:
        base = Path(run_dir)
        base = base if base.is_absolute() else ROOT / base
        defaults = {
            "user_intent_profile": base / "user_intent_profile.json",
            "recommendation_decision": base / "recommendation_decision.json",
            "evidence": base / "user_workflow_evidence.json",
            "diagnostics": base / "user_workflow_diagnostics.json",
            "validator_report": base / "user_workflow_validator_report.json",
            "model_recommendation_report_json": base / "model_recommendation_report.json",
            "model_recommendation_report_md": base / "model_recommendation_report.md",
            "final_natural_language_answer": base / "final_natural_language_answer.md",
            "final_natural_language_answer_metadata": base / "final_natural_language_answer_metadata.json",
        }
        for key, value in defaults.items():
            paths.setdefault(key, value)
    return paths


def load_artifacts(paths: dict[str, Path]) -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    for key, path in paths.items():
        if not path.exists():
            continue
        if path.suffix == ".json":
            try:
                loaded[key] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded[key] = {}
        else:
            loaded[key] = path.read_text(encoding="utf-8")
    return loaded


def collect_evidence_ids(loaded: dict[str, Any], row: dict[str, Any]) -> set[str]:
    ids: set[str] = set(str(value) for value in row.get("evidence_source_ids", []) if str(value).strip())
    evidence = loaded.get("evidence") or {}
    recommendation_report = loaded.get("model_recommendation_report_json") or {}
    recommendation = recommendation_report.get("recommendation") or {}
    decision = recommendation_report.get("recommendation_decision") or recommendation.get("recommendation_decision") or loaded.get("recommendation_decision") or {}
    ids.update(_source_ids_from_payload(evidence))
    ids.update(_source_ids_from_payload(recommendation_report.get("evidence") or {}))
    ids.update(_source_ids_from_payload(recommendation))
    ids.update(_source_ids_from_payload(decision))
    for key in ["python_workflow", "r_workflow"]:
        ids.update(_source_ids_from_payload(recommendation.get(key) or {}))
    for item in recommendation.get("alternatives_considered", []) or []:
        ids.update(_source_ids_from_payload(item))
    return {item for item in ids if item}


def collect_cited_source_ids(loaded: dict[str, Any], registry_ids: set[str]) -> set[str]:
    text = "\n".join(str(value) for value in loaded.values() if isinstance(value, str))
    cited = {source_id for source_id in registry_ids if re.search(rf"(?<![A-Za-z0-9_]){re.escape(source_id)}(?![A-Za-z0-9_])", text)}
    for match in re.findall(r"`([A-Za-z][A-Za-z0-9_:-]{2,})`", text):
        if match in registry_ids or "_docs" in match:
            cited.add(match)
    return cited


def check_metric_consistency(row: dict[str, Any], loaded: dict[str, Any], row_label: str) -> list[dict[str, Any]]:
    diagnostics = loaded.get("diagnostics") or {}
    mismatches: list[dict[str, Any]] = []
    selected = diagnostics.get("recommendation") or row.get("selected_executor_model")
    models = diagnostics.get("models") or {}
    selected_metrics = models.get(selected) or {}
    comparisons = {
        "selected_executor_model": selected,
        "test_rmse": selected_metrics.get("test_rmse"),
        "test_r2": selected_metrics.get("test_r2"),
        "target_coverage": selected_metrics.get("target_coverage"),
        "empirical_conformal_coverage": selected_metrics.get("empirical_coverage"),
        "average_interval_width": selected_metrics.get("average_interval_width"),
    }
    for key, expected in comparisons.items():
        observed = row.get(key)
        if expected is None or observed is None:
            continue
        if isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
            if abs(float(expected) - float(observed)) > 1e-3:
                mismatches.append({"row": row_label, "field": key, "row_value": observed, "artifact_value": expected})
        elif str(expected) != str(observed):
            mismatches.append({"row": row_label, "field": key, "row_value": observed, "artifact_value": expected})
    retrieval = diagnostics.get("retrieval_backend") or {}
    metadata = loaded.get("final_natural_language_answer_metadata") or {}
    for key, expected in {
        "retrieval_backend_requested": retrieval.get("requested_backend"),
        "retrieval_backend_used": retrieval.get("used_backend"),
        "llm_provider_used": metadata.get("provider"),
        "final_answer_source": metadata.get("final_answer_source"),
        "answer_validation_status": metadata.get("answer_validation_status"),
    }.items():
        observed = row.get(key)
        if expected is not None and observed is not None and str(expected) != str(observed):
            mismatches.append({"row": row_label, "field": key, "row_value": observed, "artifact_value": expected})
    return mismatches


def check_required_caveats(loaded: dict[str, Any], row_label: str) -> list[dict[str, Any]]:
    diagnostics = _flatten_diagnostics(loaded.get("diagnostics") or {})
    text = human_artifact_text(loaded).lower()
    failures: list[dict[str, Any]] = []
    checks = [
        (
            diagnostics.get("max_vif", 0.0) > 10 or diagnostics.get("condition_number", 0.0) > 30,
            "multicollinearity",
            ["multicollinearity", "vif", "coefficient"],
        ),
        (
            diagnostics.get("breusch_pagan_pvalue", 1.0) < 0.05,
            "heteroscedasticity",
            ["heteroscedastic", "hc3", "robust"],
        ),
        (
            bool(diagnostics.get("high_missingness_columns")),
            "high_missingness",
            ["missing"],
        ),
        (
            bool(diagnostics.get("high_cardinality_categorical_columns")),
            "high_cardinality_categorical",
            ["high-cardinality", "categorical", "encoding"],
        ),
        (
            bool(diagnostics.get("calibration_size")) or "conformal" in text,
            "split_conformal_intervals",
            ["conformal", "marginal", "coverage", "calibration"],
        ),
    ]
    for active, label, keywords in checks:
        if active and not any(keyword in text for keyword in keywords):
            failures.append({"row": row_label, "required_caveat": label, "message": "Required caveat keywords were not found."})
    for sentence in _split_sentences(text):
        if "conformal" in sentence and re.search(r"\bguaranteed?\b|\bguarantees?\b", sentence) and not _is_guardrail_sentence(sentence):
            failures.append({"row": row_label, "required_caveat": "split_conformal_intervals", "message": "Conformal interval text uses positive guarantee language."})
            break
    for sentence in _split_sentences(text):
        if "conditional coverage" in sentence and not _is_guardrail_sentence(sentence):
            failures.append({"row": row_label, "required_caveat": "conditional_coverage", "message": "Conditional coverage claim detected."})
            break
    return failures


def check_unsupported_claims(loaded: dict[str, Any], row_label: str) -> list[dict[str, Any]]:
    text = human_artifact_text(loaded)
    unsupported: list[dict[str, Any]] = []
    for label, pattern in OVERCLAIM_PATTERNS.items():
        for match in pattern.finditer(text):
            sentence = _sentence_around(text, match.start()).strip()
            lowered = sentence.lower()
            if _is_guardrail_sentence(lowered):
                continue
            if label == "best_model" and "among tested" in lowered:
                continue
            unsupported.append({"row": row_label, "claim": label, "excerpt": sentence[:240]})
    return unsupported


def check_advisor_writer_architecture(loaded: dict[str, Any], row_label: str) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    recommendation_report = loaded.get("model_recommendation_report_json") or {}
    recommendation = recommendation_report.get("recommendation") or {}
    final_metadata = loaded.get("final_natural_language_answer_metadata") or {}
    intent = recommendation_report.get("user_intent_profile") or recommendation.get("user_intent_profile") or loaded.get("user_intent_profile") or {}
    decision = recommendation_report.get("recommendation_decision") or recommendation.get("recommendation_decision") or loaded.get("recommendation_decision") or {}
    diagnostics = loaded.get("diagnostics") or {}

    if not intent:
        failures.append({"row": row_label, "field": "UserIntentProfile", "message": "Structured user intent profile is missing."})
    else:
        required_intent = [
            "free_text_intent_summary",
            "performance_priority",
            "interpretability_priority",
            "robustness_priority",
            "uncertainty_priority",
            "software_preference",
            "audience",
            "risk_tolerance",
            "requested_outputs",
            "constraints_preferences",
            "negative_preferences",
            "ambiguities",
        ]
        missing = [field for field in required_intent if field not in intent]
        if missing:
            failures.append({"row": row_label, "field": "UserIntentProfile", "message": "Intent profile is incomplete.", "missing_fields": missing})
        if intent.get("recommended_model") or intent.get("model") or intent.get("model_family"):
            failures.append({"row": row_label, "field": "UserIntentProfile", "message": "Intent profile contains a concrete model recommendation."})

    if not decision:
        failures.append({"row": row_label, "field": "RecommendationDecision", "message": "Structured recommendation decision is missing."})
    else:
        required_decision = [
            "executor_selected_model",
            "advisor_recommended_model",
            "executor_leaderboard_summary",
            "rag_evidence_used_for_recommendation",
            "trade_offs",
            "decision_method",
        ]
        missing = [field for field in required_decision if field not in decision]
        if missing:
            failures.append({"row": row_label, "field": "RecommendationDecision", "message": "Recommendation decision is incomplete.", "missing_fields": missing})
        if not decision.get("rag_evidence_used_for_recommendation"):
            failures.append({"row": row_label, "field": "RecommendationDecision", "message": "Decision lacks evidence source IDs."})
        executor = decision.get("executor_selected_model") or diagnostics.get("recommendation")
        advisor = decision.get("advisor_recommended_model")
        if executor and advisor and str(executor) != str(advisor):
            if not decision.get("trade_offs"):
                failures.append({"row": row_label, "field": "RecommendationDecision", "message": "Advisor/executor difference lacks trade-off explanation."})
            if not decision.get("why_recommendation_may_differ_from_executor"):
                failures.append({"row": row_label, "field": "RecommendationDecision", "message": "Advisor/executor difference lacks explicit rationale."})

    required_metadata = [
        "advisor_provider_requested",
        "advisor_model_requested",
        "writer_provider_requested",
        "writer_model_requested",
        "intent_extraction_method",
        "recommendation_decision_method",
    ]
    missing_metadata = [field for field in required_metadata if final_metadata.get(field) is None]
    if missing_metadata:
        failures.append({"row": row_label, "field": "advisor_writer_metadata", "message": "Advisor/writer metadata is incomplete.", "missing_fields": missing_metadata})
    return failures


def check_provider_backend_transparency(row: dict[str, Any], loaded: dict[str, Any], row_label: str) -> dict[str, Any]:
    metadata = loaded.get("final_natural_language_answer_metadata") or {}
    diagnostics = loaded.get("diagnostics") or {}
    retrieval = diagnostics.get("retrieval_backend") or {}
    requested_provider = row.get("llm_provider_requested") or metadata.get("writer_provider_requested")
    used_provider = row.get("llm_provider_used") or metadata.get("writer_provider_used") or metadata.get("provider")
    if used_provider is None and requested_provider == "deterministic":
        used_provider = "deterministic"
    provider_status = row.get("provider_status") or metadata.get("provider_status") or metadata.get("final_answer_source")
    required = {
        "requested_provider": requested_provider,
        "used_provider": used_provider,
        "requested_backend": row.get("retrieval_backend_requested") or retrieval.get("requested_backend"),
        "used_backend": row.get("retrieval_backend_used") or retrieval.get("used_backend"),
        "fallback_status": row.get("retrieval_fallback_used") if row.get("retrieval_fallback_used") is not None else retrieval.get("fallback_used"),
        "provider_status": provider_status,
        "advisor_provider_requested": row.get("advisor_provider_requested") or metadata.get("advisor_provider_requested"),
        "advisor_model_requested": row.get("advisor_model_requested") or metadata.get("advisor_model_requested"),
        "writer_provider_requested": row.get("writer_provider_requested") or metadata.get("writer_provider_requested"),
        "writer_model_requested": row.get("writer_model_requested") or metadata.get("writer_model_requested"),
    }
    missing = sorted(key for key, value in required.items() if value is None)
    return {"row": row_label, "passed": not missing, "missing_fields": missing, **required}


def load_registry_source_ids() -> set[str]:
    if not SOURCE_REGISTRY_PATH.exists():
        return set()
    payload = yaml.safe_load(SOURCE_REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    sources = payload.get("sources", payload)
    if isinstance(sources, dict):
        return set(str(key) for key in sources)
    if isinstance(sources, list):
        return set(
            str(item.get("source_id") or item.get("id"))
            for item in sources
            if isinstance(item, dict) and (item.get("source_id") or item.get("id"))
        )
    return set()


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Citation And Evidence Faithfulness Report",
        "",
        f"Generated at: `{payload.get('generated_at')}`.",
        f"Overall status: `{payload.get('overall_status')}`.",
        "",
        "## Summary",
        "",
        f"- Checked artifacts: `{len(payload.get('checked_artifacts', []))}`",
        f"- Passed checks: `{len(payload.get('passed_checks', []))}`",
        f"- Failed checks: `{len(payload.get('failed_checks', []))}`",
        f"- Warnings: `{len(payload.get('warnings', []))}`",
        f"- Unsupported claims: `{len(payload.get('unsupported_claims', []))}`",
        f"- Metric mismatches: `{len(payload.get('metric_mismatches', []))}`",
        f"- Missing evidence: `{len(payload.get('missing_evidence', []))}`",
        f"- Caveat failures: `{len(payload.get('caveat_failures', []))}`",
        f"- Architecture failures: `{len(payload.get('architecture_failures', []))}`",
        "",
    ]
    for section, key in [
        ("Failed Checks", "failed_checks"),
        ("Warnings", "warnings"),
        ("Unsupported Claims", "unsupported_claims"),
        ("Metric Mismatches", "metric_mismatches"),
        ("Missing Evidence", "missing_evidence"),
        ("Caveat Failures", "caveat_failures"),
        ("Architecture Failures", "architecture_failures"),
    ]:
        lines.extend([f"## {section}", ""])
        values = payload.get(key, [])
        if not values:
            lines.append("None.")
        else:
            for item in values:
                lines.append(f"- `{item.get('row', item.get('check', 'global'))}`: {json.dumps(item, sort_keys=True)}")
        lines.append("")
    return "\n".join(lines)


def artifact_text(loaded: dict[str, Any]) -> str:
    parts: list[str] = []
    for value in loaded.values():
        if isinstance(value, str):
            parts.append(value)
        else:
            parts.append(json.dumps(value, sort_keys=True, default=str))
    return "\n".join(parts)


def human_artifact_text(loaded: dict[str, Any]) -> str:
    return "\n".join(str(value) for value in loaded.values() if isinstance(value, str))


def _source_ids_from_payload(payload: Any) -> set[str]:
    ids: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"source_id", "source_ids", "evidence_source_ids", "retrieved_source_ids"}:
                if isinstance(value, list):
                    ids.update(str(item) for item in value if str(item).strip())
                elif value:
                    ids.add(str(value))
            else:
                ids.update(_source_ids_from_payload(value))
    elif isinstance(payload, list):
        for item in payload:
            ids.update(_source_ids_from_payload(item))
    return ids


def _flatten_diagnostics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    flattened = dict(diagnostics.get("diagnostics") or {})
    for key, value in diagnostics.items():
        flattened.setdefault(key, value)
    return flattened


def _sentence_around(text: str, index: int) -> str:
    start = max(text.rfind(".", 0, index), text.rfind("\n", 0, index))
    end_candidates = [pos for pos in [text.find(".", index), text.find("\n", index)] if pos != -1]
    end = min(end_candidates) if end_candidates else len(text)
    return text[start + 1 : end + 1]


def _split_sentences(text: str) -> list[str]:
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]


def _is_guardrail_sentence(sentence: str) -> bool:
    lowered = re.sub(r"[*_`]+", "", sentence.lower())
    guardrails = [
        "not ",
        " no ",
        "without",
        "avoid",
        "do not",
        "does not",
        "doesn't",
        "don't",
        "cannot",
        "can't",
        "should not",
        "must not",
        "isn't",
        "aren't",
        "are not",
        "is not",
        "won't",
        "will not",
        "not be",
        "not claim",
        "not conditional",
        "not cause-and-effect",
        "no conditional",
        "no causal",
    ]
    return any(marker in f" {lowered} " for marker in guardrails)


def _project_relative(path: Path) -> Path:
    try:
        return path.resolve().relative_to(ROOT)
    except ValueError:
        return path


if __name__ == "__main__":
    raise SystemExit(main())
