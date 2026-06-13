from __future__ import annotations

from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.agents.recommendation_decision import heuristic_recommendation_decision
from autostats_agent.agents.user_intent import heuristic_intent_profile
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


def _diagnostics(selected: str = "hist_gradient_boosting") -> dict:
    models = {
        "ridge": {"test_rmse": 10.0, "test_r2": 0.7, "target_coverage": 0.9, "empirical_coverage": 0.9, "average_interval_width": 4.0},
        "lasso": {"test_rmse": 11.0, "test_r2": 0.68, "target_coverage": 0.9, "empirical_coverage": 0.9, "average_interval_width": 4.3},
        "hist_gradient_boosting": {"test_rmse": 8.0, "test_r2": 0.82, "target_coverage": 0.9, "empirical_coverage": 0.91, "average_interval_width": 3.5},
        "random_forest": {"test_rmse": 8.6, "test_r2": 0.8, "target_coverage": 0.9, "empirical_coverage": 0.9, "average_interval_width": 3.8},
    }
    return {
        "workflow_ready": True,
        "recommendation": selected,
        "recommendation_reason": "The held-out comparison favored this candidate.",
        "models": models,
        "leaderboard": [
            {"model": name, "rmse": values["test_rmse"], "r2": values["test_r2"], "empirical_coverage": values["empirical_coverage"], "average_interval_width": values["average_interval_width"], "selected": name == selected}
            for name, values in models.items()
        ],
        "diagnostics": {"max_vif": 3.0, "breusch_pagan_pvalue": 0.4},
    }


def test_recommendation_decision_uses_metrics_for_performance_request() -> None:
    intent = heuristic_intent_profile("I want the most accurate model with 90 percent prediction intervals. Interpretability is secondary.")
    base_recommendation = {
        "primary_model_family": "regularized_linear_models",
        "evidence_source_ids": ["sklearn_ridgecv_docs", "sklearn_hist_gradient_boosting_docs", "mapie_regression_docs"],
        "python_workflow": {"evidence_source_ids": ["sklearn_ridgecv_docs"]},
        "r_workflow": {"evidence_source_ids": ["r_glmnet_docs"]},
    }

    decision = heuristic_recommendation_decision(
        intent_profile=intent,
        recommendation=base_recommendation,
        diagnostics=_diagnostics(),
        evidence_payload={"source_ids": ["sklearn_hist_gradient_boosting_docs"]},
        validator_report={"approved": True},
        advisor_provider_requested="deterministic",
        advisor_model_requested=None,
        advisor_provider_used=None,
        advisor_model_used=None,
    )

    assert decision.executor_selected_model == "hist_gradient_boosting"
    assert decision.advisor_recommended_model == "hist_gradient_boosting"
    assert decision.interpretable_baseline == "ridge"
    assert decision.trade_offs
    assert "sklearn_hist_gradient_boosting_docs" in decision.rag_evidence_used_for_recommendation


def test_model_advisor_preserves_interpretability_intent_against_executor_winner() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_decision",
        user_request="I need an explainable model for a non-technical manager. I prefer R and need 90 percent prediction intervals.",
        dataset_path="dataset.csv",
        target="target",
        objective=["prediction", "conformal_prediction"],
        problem_type="regression",
        workflow_ready=True,
        target_coverage=0.9,
    )
    intent = heuristic_intent_profile(spec.user_request)

    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics=_diagnostics(), user_intent_profile=intent, advisor_provider_requested="deterministic")
    decision = recommendation.recommendation_decision

    assert recommendation.primary_model_family == "regularized_linear_models"
    assert decision["executor_selected_model"] == "hist_gradient_boosting"
    assert decision["advisor_recommended_model"] == "regularized_linear_models"
    assert decision["why_recommendation_may_differ_from_executor"]
    assert recommendation.software_preference == "r"
