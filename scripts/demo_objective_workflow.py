#!/usr/bin/env python
"""Run objective-dependent recommendation summaries over the synthetic diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.objective_classifier import ObjectiveClassifierAgent
from autostats_agent.agents.software_recommender import SoftwareRecommenderAgent
from autostats_agent.config import get_settings
from autostats_agent.orchestration.graph import run_synthetic_workflow


OBJECTIVE_REQUESTS = {
    "prediction": "Predict tabular regression outcomes with cross-validation and leakage prevention.",
    "classical_inference": "Estimate coefficients with p-values, confidence intervals, and robust standard errors.",
    "interpretable_ml": "Build an interpretable model for nonlinear tabular regression with feature effects.",
    "conformal_prediction": "Generate conformal prediction intervals with target coverage for tabular regression.",
}


def main() -> int:
    settings = get_settings()
    result = run_synthetic_workflow()
    metrics = result["metrics"]
    validator = result["validator_report"]
    diagnostics = metrics["diagnostics"]

    classifier = ObjectiveClassifierAgent()
    recommender = SoftwareRecommenderAgent()
    objective_results = {}

    for objective, request in OBJECTIVE_REQUESTS.items():
        classification = classifier.classify(request)
        software = recommender.recommend(classification, diagnostics=diagnostics)
        objective_results[objective] = {
            "request": request,
            "classification": classification.model_dump(),
            "software_recommendations": [item.model_dump() for item in software],
            "recommendation": _recommend_for_objective(objective, metrics, validator),
        }

    json_path = settings.reports_dir / "objective_demo_recommendations.json"
    md_path = settings.reports_dir / "objective_demo_summary.md"
    json_path.write_text(json.dumps(objective_results, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(_render_markdown(objective_results), encoding="utf-8")
    print(f"objective_json: {json_path}")
    print(f"objective_summary: {md_path}")
    return 0


def _recommend_for_objective(objective: str, metrics: dict, validator: dict) -> dict:
    diagnostics = metrics["diagnostics"]
    if objective == "prediction":
        return {
            "status": "approved" if validator.get("approved") else "blocked",
            "model": metrics["recommendation"],
            "rationale": "Use the Validator-approved synthetic-demo model; describe Ridge as conservative because RMSE improvement over OLS is marginal.",
            "blocked_claims": ["causal interpretation", "test-set tuning", "unstable OLS coefficient interpretation"],
        }
    if objective == "classical_inference":
        return {
            "status": "partially_allowed_with_caveats",
            "model": "OLS with HC3 robust covariance for limited inference",
            "rationale": "Robust covariance is appropriate when heteroscedasticity is detected, but severe multicollinearity blocks stable individual coefficient interpretation.",
            "blocked_claims": ["stable individual coefficient interpretation", "classical OLS p-values", "causal effects"],
            "diagnostic_flags": {
                "max_vif": diagnostics["max_vif"],
                "breusch_pagan_pvalue": diagnostics["breusch_pagan_pvalue"],
            },
        }
    if objective == "interpretable_ml":
        return {
            "status": "candidate_only",
            "model": "regularized linear model or GAM candidate",
            "rationale": "Ridge is stable but not fully interpretable for individual effects under collinearity; a GAM may help nonlinear effect visualization but needs validation and caveats.",
            "blocked_claims": ["causal feature effects", "unqualified black-box importance"],
        }
    if objective == "conformal_prediction":
        return {
            "status": "blocked_until_interval_workflow_is_run",
            "model": "ridge plus split conformal wrapper",
            "rationale": "Conformal prediction requires a separate calibration design, target coverage, empirical coverage, interval width, and exchangeability statement.",
            "blocked_claims": ["coverage guarantee without calibration split", "conditional coverage without stronger method-specific evidence"],
        }
    return {"status": "unknown", "model": None, "rationale": "Objective not recognized.", "blocked_claims": []}


def _render_markdown(results: dict) -> str:
    lines = ["# Objective-Dependent Recommendation Demo", ""]
    for objective, payload in results.items():
        rec = payload["recommendation"]
        lines.extend(
            [
                f"## {objective}",
                "",
                f"- Primary objective: `{payload['classification']['primary_objective']}`",
                f"- Status: `{rec['status']}`",
                f"- Model/workflow: `{rec['model']}`",
                f"- Rationale: {rec['rationale']}",
                f"- Blocked claims: {', '.join(rec['blocked_claims'])}",
                "",
            ]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
