from __future__ import annotations

from autostats_agent.agents.objective_classifier import ObjectiveClassifierAgent


def test_prediction_objective_blocks_causal_claims() -> None:
    result = ObjectiveClassifierAgent().classify("Predict tabular regression outcomes with RMSE and cross-validation.")
    assert result.primary_objective == "prediction"
    assert "prediction" in result.objective_tags
    assert "cross_validation" in result.required_diagnostics
    assert any("causal claims" in claim for claim in result.forbidden_claims)


def test_causal_objective_requires_identification_fields() -> None:
    result = ObjectiveClassifierAgent().classify("Estimate a causal effect from observational data.")
    assert result.primary_objective == "causal_inference"
    assert "identification_assumptions" in result.required_diagnostics
    assert {"treatment", "outcome", "confounders"} <= set(result.missing_information)


def test_survival_objective_requires_censoring_information() -> None:
    result = ObjectiveClassifierAgent().classify("Fit a Cox model for right-censored time-to-event data.")
    assert result.primary_objective == "survival_analysis"
    assert "censoring_summary" in result.required_diagnostics
    assert "duration_variable" in result.missing_information
    assert any("censored observations" in claim for claim in result.forbidden_claims)


def test_conformal_objective_requires_coverage() -> None:
    result = ObjectiveClassifierAgent().classify("Give conformal prediction intervals for tabular regression.")
    assert result.primary_objective == "conformal_prediction"
    assert "calibration_split" in result.required_diagnostics
    assert "target_coverage" in result.missing_information
