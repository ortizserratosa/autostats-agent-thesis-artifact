from __future__ import annotations

from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


def test_model_advisor_recommends_regularized_regression_with_conformal_guardrails() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_prediction",
        user_request="Predict revenue and produce 90 percent prediction intervals.",
        dataset_path="dataset.csv",
        target="revenue",
        objective=["prediction", "conformal_prediction"],
        problem_type="regression",
        workflow_ready=True,
        target_coverage=0.9,
    )

    recommendation = ModelAdvisorAgent().recommend(
        spec,
        diagnostics={"workflow_ready": True, "diagnostics": {"max_vif": 13.2, "breusch_pagan_pvalue": 0.03}},
    )

    assert recommendation.primary_model_family == "regularized_linear_models"
    assert "RidgeCV" in recommendation.primary_methods
    assert "calibration_split" in recommendation.required_diagnostics
    assert "sklearn_ridgecv_docs" in recommendation.python_workflow.evidence_source_ids
    assert "r_glmnet_docs" in recommendation.r_workflow.evidence_source_ids
    assert any("conditional coverage" in claim for claim in recommendation.forbidden_claims)


def test_model_advisor_blocks_survival_without_duration_and_event() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_survival",
        user_request="Run a survival model for churn.",
        objective=["survival_analysis"],
        problem_type="survival",
        workflow_ready=False,
    )

    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics={"workflow_ready": False})

    assert recommendation.validator_status == "blocked"
    assert recommendation.primary_model_family == "clarification_required_survival"
    assert "duration_variable" in recommendation.missing_information
    assert "event_indicator" in recommendation.missing_information


def test_model_advisor_blocks_causal_without_identification_inputs() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_causal",
        user_request="Estimate the causal effect of discounts on sales.",
        dataset_path="dataset.csv",
        target="sales",
        objective=["causal_inference"],
        problem_type="causal",
        workflow_ready=False,
    )

    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics={"workflow_ready": False})

    assert recommendation.validator_status == "blocked"
    assert "treatment" in recommendation.missing_information
    assert "confounders" in recommendation.missing_information
    assert any(item.method_or_family == "Predictive regression as causal effect estimator" for item in recommendation.alternatives_considered)


def test_model_advisor_recommends_bayesian_workflow_when_requested() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_bayes",
        user_request="Fit a Bayesian regression and report posterior uncertainty.",
        dataset_path="dataset.csv",
        target="y",
        objective=["bayesian_modeling"],
        problem_type="regression",
        workflow_ready=True,
    )

    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics={"workflow_ready": True})

    assert recommendation.primary_model_family == "bayesian_modeling"
    assert "PyMC" in recommendation.python_workflow.packages
    assert "brms" in recommendation.r_workflow.packages
    assert "posterior_predictive_checks" in recommendation.required_diagnostics
