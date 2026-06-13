from __future__ import annotations

from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.agents.scientific_writer import ScientificWriterAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


def test_scientific_writer_deterministic_answer_preserves_validator_block() -> None:
    spec = WorkflowSpec(
        workflow_id="wf_writer",
        user_request="Estimate the causal effect of treatment on outcome.",
        target="outcome",
        objective=["causal_inference"],
        problem_type="causal",
        workflow_ready=False,
    )
    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics={"workflow_ready": False})
    validator_report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics={"workflow_ready": False})

    text, metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics={"workflow_ready": False},
        evidence_payload={"source_ids": recommendation.evidence_source_ids},
        validator_report=validator_report,
        generation_mode="deterministic",
    )

    assert "I cannot give a final executable recommendation yet" in text
    assert "clarification_required_causal" not in text
    assert "workflow_not_ready" not in text
    assert "What I still need from you:" in text
    assert metadata["validator_approved"] is False
    assert metadata["retrieved_source_ids"] == recommendation.evidence_source_ids
