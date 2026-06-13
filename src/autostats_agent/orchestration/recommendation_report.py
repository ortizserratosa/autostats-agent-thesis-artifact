"""Recommendation report rendering for the final MVP workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autostats_agent.config import get_settings
from autostats_agent.contracts import ModelRecommendation, model_to_dict


REPORT_JSON_NAME = "model_recommendation_report.json"
REPORT_MD_NAME = "model_recommendation_report.md"


def recommendation_to_json_payload(
    recommendation: ModelRecommendation | dict[str, Any],
    *,
    spec: dict[str, Any],
    diagnostics: dict[str, Any],
    validator_report: dict[str, Any],
    evidence_payload: dict[str, Any],
    retrieval_metadata: dict[str, Any],
) -> dict[str, Any]:
    recommendation_payload = model_to_dict(recommendation)
    return {
        "schema_version": 1,
        "workflow_id": spec.get("workflow_id"),
        "workflow_ready": bool(diagnostics.get("workflow_ready", spec.get("workflow_ready", False))),
        "objective": spec.get("objective", []),
        "problem_type": spec.get("problem_type"),
        "user_intent_profile": recommendation_payload.get("user_intent_profile", {}),
        "recommendation_decision": recommendation_payload.get("recommendation_decision", {}),
        "advisor_metadata": recommendation_payload.get("advisor_metadata", {}),
        "recommendation": recommendation_payload,
        "validator_report": validator_report,
        "retrieval_backend": retrieval_metadata,
        "evidence": {
            "source_ids": evidence_payload.get("source_ids", []),
            "top_evidence": evidence_payload.get("top_evidence", []),
            "evidence_cards": evidence_payload.get("evidence_cards", []),
        },
        "diagnostics": diagnostics,
    }


def write_recommendation_reports(
    recommendation: ModelRecommendation | dict[str, Any],
    *,
    spec: dict[str, Any],
    diagnostics: dict[str, Any],
    validator_report: dict[str, Any],
    evidence_payload: dict[str, Any],
    retrieval_metadata: dict[str, Any],
    reports_dir: Path | None = None,
) -> dict[str, Path]:
    reports_dir = reports_dir or get_settings().reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = recommendation_to_json_payload(
        recommendation,
        spec=spec,
        diagnostics=diagnostics,
        validator_report=validator_report,
        evidence_payload=evidence_payload,
        retrieval_metadata=retrieval_metadata,
    )
    json_path = reports_dir / REPORT_JSON_NAME
    md_path = reports_dir / REPORT_MD_NAME
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_recommendation_markdown(payload), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def render_recommendation_markdown(payload: dict[str, Any]) -> str:
    recommendation = payload.get("recommendation", {})
    validator = payload.get("validator_report", {})
    diagnostics = payload.get("diagnostics", {})
    retrieval = payload.get("retrieval_backend", {})
    evidence = payload.get("evidence", {})
    spec_objective = payload.get("objective", [])
    intent = payload.get("user_intent_profile", {})
    decision = payload.get("recommendation_decision", {})

    lines = [
        "# Model Recommendation Report",
        "",
        "## 1. Objective Interpretation",
        "",
        _sentence(
            [
                f"Interpreted objectives: {_comma_code(recommendation.get('interpreted_objective') or spec_objective)}.",
                f"Problem type: `{recommendation.get('problem_type', 'unknown')}`.",
                f"Workflow ready: `{payload.get('workflow_ready')}`.",
            ]
        ),
        "",
        "## 2. User Intent Profile",
        "",
        *_intent_lines(intent),
        "",
        "## 3. Recommendation Decision",
        "",
        *_decision_lines(decision),
        "",
        "## 4. Primary Recommendation",
        "",
        _sentence(
            [
                f"Primary family: `{recommendation.get('primary_model_family', 'unknown')}`.",
                f"Methods: {_comma_code(recommendation.get('primary_methods', [])) or '`none`'}.",
                f"Strength: `{recommendation.get('recommendation_strength', 'unknown')}`.",
                f"Validator status: `{recommendation.get('validator_status', 'unknown')}`.",
            ]
        ),
        "",
        "## 5. Why This Is Recommended",
        "",
        *_as_bullets(recommendation.get("rationale", []), fallback="No rationale was available."),
        "",
        "## 6. Required Diagnostics",
        "",
        *_as_bullets(recommendation.get("required_diagnostics", []), fallback="No required diagnostics were listed."),
        "",
        "## 7. Python Workflow",
        "",
        *_workflow_lines(recommendation.get("python_workflow", {})),
        "",
        "## 8. R Workflow",
        "",
        *_workflow_lines(recommendation.get("r_workflow", {})),
        "",
        "## 9. Alternatives Considered",
        "",
        *_alternatives_lines(recommendation.get("alternatives_considered", [])),
        "",
        "## 10. Evidence And Provenance",
        "",
        f"Evidence status: `{recommendation.get('evidence_status', 'unknown')}`.",
        f"Recommendation source IDs: {_comma_code(recommendation.get('evidence_source_ids', [])) or '`none`'}.",
        f"Decision source IDs: {_comma_code(decision.get('rag_evidence_used_for_recommendation', [])) or '`none`'}.",
        f"Retrieved source IDs: {_comma_code(evidence.get('source_ids', [])) or '`none`'}.",
        (
            "Retrieval backend: "
            f"requested `{retrieval.get('requested_backend', retrieval.get('requested', 'unknown'))}`, "
            f"used `{retrieval.get('used_backend', retrieval.get('used', 'unknown'))}`, "
            f"fallback `{retrieval.get('fallback_used', False)}`."
        ),
        "",
        "## 11. Validator Gate",
        "",
        f"Approved: `{validator.get('approved', False)}`.",
        f"RAG support check: `{validator.get('rag_support_check', 'unknown')}`.",
        *_validator_issue_lines(validator),
        "",
        "## 12. Limitations And Forbidden Claims",
        "",
        *_as_bullets(recommendation.get("limitations", []) + recommendation.get("forbidden_claims", []), fallback="No limitations were listed."),
        "",
        "## 13. Clarification State",
        "",
        *_clarification_lines(recommendation, diagnostics),
        "",
    ]
    return "\n".join(lines)


def _intent_lines(intent: dict[str, Any]) -> list[str]:
    if not intent:
        return ["No structured user intent profile was recorded."]
    return [
        f"Summary: {intent.get('free_text_intent_summary', 'not available')}",
        (
            "Priorities: "
            f"performance `{intent.get('performance_priority', 'unclear')}`, "
            f"interpretability `{intent.get('interpretability_priority', 'unclear')}`, "
            f"robustness `{intent.get('robustness_priority', 'unclear')}`, "
            f"simplicity `{intent.get('simplicity_priority', 'unclear')}`, "
            f"uncertainty `{intent.get('uncertainty_priority', 'unclear')}`."
        ),
        (
            "Context: "
            f"software `{intent.get('software_preference', 'unclear')}`, "
            f"audience `{intent.get('audience', 'unclear')}`, "
            f"risk tolerance `{intent.get('risk_tolerance', 'unclear')}`."
        ),
        f"Requested outputs: {_comma_code(intent.get('requested_outputs', [])) or '`none`'}.",
        f"Constraints/preferences: {_comma_code(intent.get('constraints_preferences', [])) or '`none`'}.",
        f"Negative preferences: {_comma_code(intent.get('negative_preferences', [])) or '`none`'}.",
        f"Ambiguities: {_comma_code(intent.get('ambiguities', [])) or '`none`'}.",
        f"Extraction method: `{intent.get('extraction_method', 'unknown')}`.",
    ]


def _decision_lines(decision: dict[str, Any]) -> list[str]:
    if not decision:
        return ["No structured RecommendationDecision was recorded."]
    lines = [
        f"Executor-selected model: `{decision.get('executor_selected_model', 'unknown')}` via `{decision.get('executor_ranking_metric', 'unknown')}`.",
        f"Advisor-recommended model/workflow: `{decision.get('advisor_recommended_model', 'unknown')}` / `{decision.get('advisor_recommended_workflow', 'unknown')}`.",
        f"Performance candidate: `{decision.get('performance_candidate')}`. Interpretable baseline: `{decision.get('interpretable_baseline')}`. Nonlinear benchmark: `{decision.get('nonlinear_benchmark')}`.",
        f"Decision method: `{decision.get('decision_method', 'unknown')}`. Confidence: `{decision.get('confidence', 'unknown')}`.",
    ]
    if decision.get("why_recommendation_may_differ_from_executor"):
        lines.append(f"Executor/advisor difference: {decision.get('why_recommendation_may_differ_from_executor')}")
    lines.append("Trade-offs:")
    lines.extend(_as_bullets(decision.get("trade_offs", []), fallback="No trade-offs were recorded."))
    lines.append("Diagnostic constraints:")
    lines.extend(_as_bullets(decision.get("diagnostic_constraints", []), fallback="No diagnostic constraints were recorded."))
    return lines


def _workflow_lines(workflow: dict[str, Any]) -> list[str]:
    lines = [f"Packages: {_comma_code(workflow.get('packages', [])) or '`none`'}."]
    steps = workflow.get("workflow_steps", [])
    lines.extend(_as_bullets(steps, fallback="No workflow steps were listed."))
    source_ids = workflow.get("evidence_source_ids", [])
    lines.append(f"Workflow source IDs: {_comma_code(source_ids) or '`none`'}.")
    caveats = workflow.get("caveats", [])
    if caveats:
        lines.append("Caveats:")
        lines.extend(_as_bullets(caveats))
    return lines


def _alternatives_lines(alternatives: list[dict[str, Any]]) -> list[str]:
    if not alternatives:
        return ["No alternatives were listed."]
    lines: list[str] = []
    for item in alternatives:
        lines.append(
            "- "
            f"`{item.get('method_or_family', 'unknown')}`: {item.get('status', 'unknown')} - "
            f"{item.get('reason', '')} Sources: {_comma_code(item.get('evidence_source_ids', [])) or '`none`'}."
        )
    return lines


def _validator_issue_lines(validator: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for issue in validator.get("blocking_issues", []):
        lines.append(f"- Blocking issue: {issue.get('issue', 'unknown')} Required fix: {issue.get('required_fix', '')}")
    for blocked in validator.get("blocked_recommendations", []):
        lines.append(f"- Blocked recommendation: {blocked.get('model', 'unknown')} Reason: {blocked.get('reason', '')}")
    for warning in validator.get("non_blocking_warnings", []):
        lines.append(f"- Warning: {warning}")
    return lines or ["- No validator issues were reported."]


def _clarification_lines(recommendation: dict[str, Any], diagnostics: dict[str, Any]) -> list[str]:
    missing = recommendation.get("missing_information", [])
    questions = recommendation.get("clarification_questions", [])
    if not missing and diagnostics.get("workflow_ready", True):
        return ["No clarification questions are blocking this recommendation."]
    lines = []
    if missing:
        lines.append(f"Missing information: {_comma_code(missing)}.")
    if questions:
        lines.extend(_as_bullets(questions))
    if not diagnostics.get("workflow_ready", True):
        lines.append("Execution stopped before unsupported model claims were made.")
    return lines or ["Clarification state was not available."]


def _as_bullets(values: list[Any], fallback: str | None = None) -> list[str]:
    cleaned = [str(value) for value in values if str(value).strip()]
    if not cleaned:
        return [f"- {fallback}"] if fallback else []
    return [f"- {value}" for value in cleaned]


def _comma_code(values: list[Any]) -> str:
    return ", ".join(f"`{value}`" for value in values if str(value).strip())


def _sentence(parts: list[str]) -> str:
    return " ".join(part for part in parts if part)
