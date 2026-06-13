from __future__ import annotations

from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.agents.scientific_writer import ScientificWriterAgent, _strip_leading_markdown_heading
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


def test_final_answer_uses_plain_language_structure_for_approved_recommendations() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_answer_style",
        user_request="Recommend a model and software workflow for predicting target with 90 percent prediction intervals.",
        dataset_path="dataset.csv",
        target="target",
        objective=["prediction", "conformal_prediction"],
        problem_type="regression",
        workflow_ready=True,
        target_coverage=0.9,
    )
    diagnostics = {
        "workflow_ready": True,
        "target_coverage": 0.9,
        "recommendation": "ridge",
        "max_vif": 12.4,
        "breusch_pagan_pvalue": 0.03,
    }
    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics=diagnostics)
    validator_report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics=diagnostics)

    text, metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics=diagnostics,
        evidence_payload={"source_ids": recommendation.evidence_source_ids},
        validator_report=validator_report,
        generation_mode="deterministic",
    )

    assert text.startswith("Based on your goal")
    for section in [
        "Why this fits:",
        "Python workflow:",
        "R workflow:",
        "Alternatives worth checking:",
        "Prediction intervals:",
        "Important warnings:",
        "Evidence used:",
        "Next steps:",
        "What not to claim:",
    ]:
        assert section in text
    assert "workflow_not_ready" not in text
    assert "clarification_required" not in text
    assert metadata["validator_approved"] is True
    assert metadata["final_answer_source"] == "deterministic_test_mode"
    assert metadata["latency_seconds"] is not None


def test_final_answer_hides_raw_validator_codes_for_missing_target_blocks() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_answer_blocked",
        user_request="Recommend a model and software workflow for predicting target with 90 percent prediction intervals.",
        dataset_path="dataset.csv",
        objective=["prediction", "conformal_prediction"],
        problem_type="regression",
        missing_information=["target"],
        clarification_questions=["Which column should be used as the prediction target?"],
        workflow_ready=False,
        target_coverage=0.9,
    )
    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics={"workflow_ready": False})
    validator_report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics={"workflow_ready": False})

    text, metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics={"workflow_ready": False, "target_coverage": 0.9},
        evidence_payload={"source_ids": recommendation.evidence_source_ids},
        validator_report=validator_report,
        generation_mode="deterministic",
    )

    assert "I cannot give a final executable recommendation yet because the workflow is still missing the prediction target column." in text
    assert "Which column should be used as the prediction target?" in text
    assert "workflow_not_ready" not in text
    assert "clarification_required" not in text
    assert metadata["validator_approved"] is False
    assert metadata["final_answer_source"] == "deterministic_test_mode"


def test_final_answer_leads_with_r_workflow_when_requested() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_answer_r",
        user_request="Recommend a model in R for predicting target with 90 percent prediction intervals.",
        dataset_path="dataset.csv",
        target="target",
        objective=["prediction", "conformal_prediction"],
        problem_type="regression",
        workflow_ready=True,
        target_coverage=0.9,
    )
    diagnostics = {"workflow_ready": True, "target_coverage": 0.9, "recommendation": "ridge"}
    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics=diagnostics)
    validator_report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics=diagnostics)

    text, _metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics=diagnostics,
        evidence_payload={"source_ids": recommendation.evidence_source_ids},
        validator_report=validator_report,
        generation_mode="deterministic",
    )

    assert recommendation.software_preference == "r"
    assert text.index("R workflow:") < text.index("Python comparison path:")
    assert "tidymodels" in text


def test_final_answer_postprocessing_removes_only_leading_markdown_heading() -> None:
    text = "## Recommendation: Use Ridge\n\nUse RidgeCV as the primary model.\n\n## Why\nBecause it is stable."

    cleaned = _strip_leading_markdown_heading(text)

    assert cleaned.startswith("Use RidgeCV")
    assert "## Why" in cleaned
