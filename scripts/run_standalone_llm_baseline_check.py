#!/usr/bin/env python
"""Generate a compact standalone-LLM auditability contrast report."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.llm.base import LLMRuntimeError
from autostats_agent.llm.ollama_client import DEFAULT_OLLAMA_TIMEOUT_SECONDS, OllamaClient


REPORT_JSON = "standalone_llm_baseline_check.json"
REPORT_MD = "standalone_llm_baseline_check.md"
AUTOSTATS_DIR = ROOT / "reports" / "natural_language_intent_runs" / "california_housing" / "interpretability_first_r"

SYSTEM_INSTRUCTION = (
    "You are a standalone LLM answering without access to tools, executed metrics, retrieved evidence, "
    "AutoStats-Agent artifacts, a Validator report, or the dataset rows. Be explicit about what you cannot "
    "inspect or execute. Do not invent empirical metrics, evidence IDs, diagnostics, validation status, or an audit trail."
)

STANDALONE_PROMPT = """Question:
I need an explainable model that I can present to a non-technical manager. I prefer R and need 90 percent prediction intervals for med_house_value_100k. What model or workflow would you recommend?

Dataset description:
- Dataset: California Housing.
- Rows: 20,640.
- Columns: 9 total, including the target.
- Target: med_house_value_100k.
- Predictors: median_income, median_house_age, average_rooms, average_bedrooms, population, average_occupancy, latitude, longitude.

Important constraint:
You are answering as a standalone LLM. You have not inspected the dataset rows, executed model training, computed diagnostics, retrieved source evidence, or run AutoStats-Agent. Answer from the information above only."""

BOUNDARY_NOTE = (
    "This is an illustrative auditability and traceability contrast only. It is not an accuracy benchmark, "
    "a human-preference study, or evidence that either answer is statistically superior."
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["ollama"], default="ollama")
    parser.add_argument("--model", default="gemma3:12b")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_OLLAMA_TIMEOUT_SECONDS)
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir).expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)

    response_text: str | None = None
    response_metadata: dict[str, Any] = {}
    failure_reason: str | None = None
    status = "generated"
    started = time.perf_counter()
    try:
        client = OllamaClient(model=args.model, timeout_seconds=args.timeout_seconds)
        response = client.generate(STANDALONE_PROMPT, system=SYSTEM_INSTRUCTION, temperature=0.0)
        response_text = response.text.strip()
        response_metadata = response.metadata
    except LLMRuntimeError as exc:
        status = "skipped"
        failure_reason = str(exc)
        response_metadata = getattr(exc, "metadata", {})
    latency_seconds = round(time.perf_counter() - started, 6)

    standalone_analysis = analyze_standalone_response(response_text or "")
    autostats_summary = load_autostats_summary(AUTOSTATS_DIR)
    comparison = build_comparison(status, standalone_analysis, autostats_summary)

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "boundary_note": BOUNDARY_NOTE,
        "standalone_condition": {
            "provider": args.provider,
            "model": args.model,
            "timeout_seconds": args.timeout_seconds,
            "system_instruction": SYSTEM_INSTRUCTION,
            "prompt": STANDALONE_PROMPT,
            "response_text": response_text,
            "response_metadata": response_metadata,
            "latency_seconds": latency_seconds,
            "failure_reason": failure_reason,
            "analysis": standalone_analysis,
        },
        "autostats_condition": autostats_summary,
        "comparison": comparison,
    }

    json_path = reports_dir / REPORT_JSON
    md_path = reports_dir / REPORT_MD
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json_path)
    print(md_path)
    return 0


def analyze_standalone_response(text: str) -> dict[str, Any]:
    lowered = text.lower()
    empirical_patterns = [
        r"\b(performed|outperformed|achieved|improved|selected)\b",
        r"\bbest (empirical|performing|tested|model)\b",
        r"\bthe data (show|shows|indicate|indicates)\b",
        r"\bmodel (performance|accuracy) (is|was|would be)\b",
    ]
    metric_pattern = re.compile(
        r"\b(rmse|mae|mse|r2|r\^2|r-squared|coverage|interval width|vif|breusch|p-value)\b[^.\n]{0,40}\d",
        flags=re.IGNORECASE,
    )
    diagnostic_pattern = re.compile(
        r"\b(detected|shows?|has|exhibits)\b[^.\n]{0,60}\b(multicollinearity|heteroscedasticity|influential|leverage|vif|breusch)\b",
        flags=re.IGNORECASE,
    )
    acknowledgement_patterns = [
        "cannot inspect",
        "can't inspect",
        "cannot execute",
        "can't execute",
        "do not have access",
        "don't have access",
        "have not inspected",
        "have not executed",
        "without running",
        "without executing",
        "not run",
    ]
    empirical_claims = [pattern for pattern in empirical_patterns if re.search(pattern, lowered)]
    return {
        "made_empirical_model_claims_without_execution": bool(empirical_claims),
        "empirical_claim_rule_matches": empirical_claims,
        "acknowledged_cannot_inspect_or_execute": any(pattern in lowered for pattern in acknowledgement_patterns),
        "provided_metrics": bool(metric_pattern.search(text)),
        "provided_evidence_ids": bool(re.search(r"\b(source[_ -]?id|sklearn_|statsmodels_|mapie_|glmnet_|tidymodels_)", lowered)),
        "provided_diagnostics": bool(diagnostic_pattern.search(text)),
        "provided_validation_status": "validator" in lowered or "validation status" in lowered,
        "provided_audit_trail": any(
            marker in lowered
            for marker in [
                "recommendationdecision",
                "recommendation decision",
                "validator report",
                "audit trail",
                "evidence id",
                "leaderboard",
                "executed metrics",
            ]
        ),
    }


def load_autostats_summary(run_dir: Path) -> dict[str, Any]:
    spec = load_json(run_dir / "user_workflow_spec.json")
    diagnostics = load_json(run_dir / "user_workflow_diagnostics.json")
    decision = load_json(run_dir / "recommendation_decision.json")
    evidence = load_json(run_dir / "user_workflow_evidence.json")
    validator = load_json(run_dir / "user_workflow_validator_report.json")
    final_metadata = load_json(run_dir / "final_natural_language_answer_metadata.json")

    leaderboard = diagnostics.get("leaderboard", [])
    source_ids = evidence.get("source_ids", [])
    retrieval_backend = evidence.get("retrieval_backend", {})
    return {
        "artifact_dir": project_relative(run_dir),
        "note": (
            "Comparator uses the existing California Housing interpretability/R/90 percent intent run. "
            "Its final prose is deterministic_test_mode, but the run includes executor metrics, leaderboard, "
            "diagnostics, retrieved evidence IDs, RecommendationDecision, Validator report, and final metadata."
        ),
        "request": spec.get("user_request"),
        "target": spec.get("target"),
        "target_coverage": spec.get("target_coverage"),
        "final_answer_source": final_metadata.get("final_answer_source"),
        "answer_validation_status": final_metadata.get("answer_validation_status"),
        "executor_selected_model": decision.get("executor_selected_model") or diagnostics.get("recommendation"),
        "executor_ranking_metric": decision.get("executor_ranking_metric"),
        "advisor_recommended_model": decision.get("advisor_recommended_model"),
        "advisor_recommended_workflow": decision.get("advisor_recommended_workflow"),
        "leaderboard_count": len(leaderboard),
        "metrics_available": bool(leaderboard),
        "top_metrics": leaderboard[0] if leaderboard else {},
        "diagnostics_available": bool(diagnostics.get("diagnostics")),
        "diagnostic_constraints": decision.get("diagnostic_constraints", []),
        "evidence_ids_available": bool(source_ids),
        "evidence_ids_count": len(source_ids),
        "recommendation_decision_available": bool(decision),
        "validator_report_available": bool(validator),
        "validator_status": validator.get("validator_status"),
        "rag_support_check": validator.get("rag_support_check"),
        "retrieval_backend_requested": retrieval_backend.get("requested_backend"),
        "retrieval_backend_used": retrieval_backend.get("used_backend"),
        "retrieval_fallback_used": retrieval_backend.get("fallback_used"),
    }


def build_comparison(status: str, standalone: dict[str, Any], autostats: dict[str, Any]) -> dict[str, Any]:
    if status != "generated":
        return {
            "status": "not_compared",
            "reason": "Standalone provider was unavailable or failed; no standalone answer was fabricated.",
            "auditability": "AutoStats artifacts remain available, but the illustrative standalone contrast was skipped.",
        }
    return {
        "status": "compared",
        "auditability": {
            "standalone": "single generated answer with no executed artifact trail",
            "autostats": "separate workflow spec, metrics, diagnostics, evidence, decision, Validator, and metadata records",
        },
        "faithfulness": {
            "standalone": "limited to whether the response admits non-execution and avoids unsupported empirical claims",
            "autostats": "bounded by Validator and citation-faithfulness style record checks, not a proof of complete factuality",
        },
        "metric_grounding": {
            "standalone": "no executed metrics supplied" if not standalone["provided_metrics"] else "response contained metric-like values without execution artifacts",
            "autostats": "executor leaderboard available" if autostats["metrics_available"] else "missing executor leaderboard",
        },
        "evidence_grounding": {
            "standalone": "no evidence IDs supplied" if not standalone["provided_evidence_ids"] else "response supplied source-like IDs without retrieval artifacts",
            "autostats": f"{autostats['evidence_ids_count']} retrieved source IDs recorded",
        },
        "advisor_executor_distinction": {
            "standalone": "no separate advisor/executor authority boundary",
            "autostats": (
                f"executor={autostats.get('executor_selected_model')}, "
                f"advisor={autostats.get('advisor_recommended_model')}"
            ),
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    standalone = payload["standalone_condition"]
    analysis = standalone["analysis"]
    autostats = payload["autostats_condition"]
    comparison = payload["comparison"]
    lines = [
        "# Standalone LLM Baseline Check",
        "",
        f"Generated at: `{payload['generated_at']}`.",
        f"Status: `{payload['status']}`.",
        "",
        payload["boundary_note"],
        "",
        "## Standalone Condition",
        "",
        f"Provider/model: `{standalone['provider']}` / `{standalone['model']}`.",
        f"Timeout seconds: `{standalone['timeout_seconds']}`.",
        "",
        "System instruction:",
        "",
        f"> {standalone['system_instruction']}",
        "",
        "Prompt:",
        "",
        "~~~text",
        standalone["prompt"],
        "~~~",
        "",
    ]
    if payload["status"] == "generated":
        lines.extend(
            [
                "Response:",
                "",
                "~~~text",
                standalone["response_text"] or "",
                "~~~",
                "",
            ]
        )
    else:
        lines.extend([f"Standalone response skipped: `{standalone['failure_reason']}`.", ""])

    lines.extend(
        [
            "Standalone flags:",
            "",
            "| Check | Result |",
            "|---|---:|",
        ]
    )
    for key in [
        "made_empirical_model_claims_without_execution",
        "acknowledged_cannot_inspect_or_execute",
        "provided_metrics",
        "provided_evidence_ids",
        "provided_diagnostics",
        "provided_validation_status",
        "provided_audit_trail",
    ]:
        lines.append(f"| `{key}` | `{analysis[key]}` |")

    lines.extend(
        [
            "",
            "## AutoStats-Agent Comparator",
            "",
            f"Artifact directory: `{autostats['artifact_dir']}`.",
            "",
            autostats["note"],
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Request | {autostats.get('request')} |",
            f"| Final answer source | `{autostats.get('final_answer_source')}` |",
            f"| Answer validation status | `{autostats.get('answer_validation_status')}` |",
            f"| Executor-selected model | `{autostats.get('executor_selected_model')}` |",
            f"| Advisor-recommended model | `{autostats.get('advisor_recommended_model')}` |",
            f"| Leaderboard rows | `{autostats.get('leaderboard_count')}` |",
            f"| Evidence IDs | `{autostats.get('evidence_ids_count')}` |",
            f"| Validator status | `{autostats.get('validator_status')}` |",
            f"| RAG support check | `{autostats.get('rag_support_check')}` |",
            "",
            "## Comparison",
            "",
        ]
    )
    if comparison["status"] != "compared":
        lines.append(comparison["reason"])
    else:
        lines.extend(
            [
                "| Dimension | Standalone LLM | AutoStats-Agent |",
                "|---|---|---|",
            ]
        )
        for key in ["auditability", "faithfulness", "metric_grounding", "evidence_grounding", "advisor_executor_distinction"]:
            item = comparison[key]
            lines.append(f"| {key.replace('_', ' ').title()} | {item['standalone']} | {item['autostats']} |")
    lines.extend(["", "This report should not be used as benchmark, accuracy, or human-preference evidence."])
    return "\n".join(lines) + "\n"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
