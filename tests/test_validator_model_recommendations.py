from __future__ import annotations

from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.contracts import ModelRecommendation, SoftwareWorkflow


def _recommendation(**overrides) -> ModelRecommendation:
    payload = {
        "recommendation_id": "mr_test",
        "interpreted_objective": ["prediction"],
        "problem_type": "regression",
        "primary_model_family": "regularized_linear_models",
        "primary_methods": ["RidgeCV"],
        "recommendation_strength": "high",
        "rationale": ["Use split-aware regularized regression."],
        "required_diagnostics": ["train_test_split", "cross_validation"],
        "forbidden_claims": ["Do not interpret predictive performance as causal evidence."],
        "limitations": ["Associational prediction only."],
        "missing_information": [],
        "clarification_questions": [],
        "alternatives_considered": [],
        "python_workflow": SoftwareWorkflow(
            ecosystem="python",
            packages=["scikit-learn"],
            workflow_steps=["Fit RidgeCV inside a Pipeline."],
            evidence_source_ids=["sklearn_ridgecv_docs"],
        ),
        "r_workflow": SoftwareWorkflow(
            ecosystem="r",
            packages=["glmnet"],
            workflow_steps=["Tune glmnet with resampling."],
            evidence_source_ids=["r_glmnet_docs"],
        ),
        "evidence_source_ids": ["sklearn_ridgecv_docs", "r_glmnet_docs"],
        "evidence_status": "text_grounded",
        "retrieval_backend": {"used_backend": "jsonl"},
        "validator_status": "pending",
    }
    payload.update(overrides)
    return ModelRecommendation(**payload)


def test_validator_blocks_metadata_only_model_recommendation() -> None:
    report = ValidatorAgent().validate_model_recommendation(
        _recommendation(evidence_status="metadata_only"),
        diagnostics={"workflow_ready": True},
    )

    assert report["approved"] is False
    assert any(issue["issue"] == "model_recommendation_not_text_grounded" for issue in report["blocking_issues"])


def test_validator_blocks_software_workflow_without_source_ids() -> None:
    recommendation = _recommendation(
        python_workflow=SoftwareWorkflow(
            ecosystem="python",
            packages=["scikit-learn"],
            workflow_steps=["Fit a model."],
            evidence_source_ids=[],
        )
    )

    report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics={"workflow_ready": True})

    assert report["approved"] is False
    assert any(issue["issue"] == "python_workflow_lacks_evidence" for issue in report["blocking_issues"])


def test_validator_blocks_conformal_recommendation_without_calibration_split() -> None:
    recommendation = _recommendation(
        interpreted_objective=["prediction", "conformal_prediction"],
        primary_model_family="regularized_linear_models",
        required_diagnostics=["empirical_coverage"],
        evidence_source_ids=["mapie_docs", "angelopoulos_bates_conformal"],
        evidence_status="mixed",
    )

    report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics={"workflow_ready": True})

    assert report["approved"] is False
    assert any(issue["issue"] == "conformal_missing_calibration_split" for issue in report["blocking_issues"])


def test_validator_blocks_clarification_required_recommendation() -> None:
    recommendation = _recommendation(
        primary_model_family="clarification_required_causal",
        interpreted_objective=["causal_inference"],
        problem_type="causal",
        missing_information=["treatment", "confounders", "estimand"],
        evidence_source_ids=["dowhy_docs", "econml_docs"],
        evidence_status="mixed",
    )

    report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics={"workflow_ready": False})

    assert report["approved"] is False
    assert any(blocked["model"] == "clarification_required_causal" for blocked in report["blocked_recommendations"])
