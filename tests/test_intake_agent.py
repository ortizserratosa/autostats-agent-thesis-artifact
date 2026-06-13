from __future__ import annotations

from autostats_agent.agents.intake_agent import IntakeAgent


def test_intake_agent_creates_ready_conformal_workflow_spec() -> None:
    spec = IntakeAgent().create_spec(
        user_request="I want 90 percent prediction intervals for y using this dataset",
        dataset_path=None,
        target="y",
    )
    payload = spec.to_dict()
    assert payload["workflow_ready"] is True
    assert payload["target"] == "y"
    assert "prediction" in payload["objective"]
    assert "conformal_prediction" in payload["objective"]
    assert payload["problem_type"] == "regression"
    assert payload["target_coverage"] == 0.9
    assert "calibration_split" in payload["required_diagnostics"]
    assert "prediction_intervals" in payload["required_outputs"]


def test_intake_agent_blocks_execution_when_target_missing() -> None:
    spec = IntakeAgent().create_spec(user_request="I want 90 percent prediction intervals for the outcome")
    payload = spec.to_dict()
    assert payload["workflow_ready"] is False
    assert "target" in payload["missing_information"]
    assert "Which column should be used as the prediction target?" in payload["clarification_questions"]


def test_intake_agent_requires_survival_columns() -> None:
    spec = IntakeAgent().create_spec(user_request="Fit a Cox survival model for right-censored data", target="status")
    payload = spec.to_dict()
    assert payload["workflow_ready"] is False
    assert payload["problem_type"] == "survival"
    assert "time_column" in payload["missing_information"]
    assert "event_column" in payload["missing_information"]
