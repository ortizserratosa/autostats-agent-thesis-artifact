from __future__ import annotations

from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.agents.scientific_writer import ScientificWriterAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.llm.base import LLMResponse
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


class _FakeLLMClient:
    provider = "ollama"
    model = "gemma3:12b"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> LLMResponse:
        self.prompts.append(prompt)
        if not self._responses:
            raise AssertionError("No fake LLM responses remain for this test.")
        text = self._responses.pop(0)
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            metadata={"requested_model": self.model, "used_model": self.model},
        )


def _approved_recommendation_bundle() -> tuple[dict, dict, dict]:
    spec = WorkflowSpec(
        workflow_id="wf_llm_repair_loop",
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
    return recommendation, diagnostics, validator_report


def test_repair_loop_retries_rejected_llm_draft_and_returns_validated_answer(monkeypatch) -> None:
    recommendation, diagnostics, validator_report = _approved_recommendation_bundle()
    client = _FakeLLMClient(
        [
            "This workflow proves causal impact and guarantees conditional coverage for every subgroup.",
            "Based on your goal, I would start with RidgeCV or ElasticNetCV as the main baseline. I would implement the workflow with scikit-learn plus MAPIE in Python, or glmnet and conformalInference in R, while avoiding causal claims and conditional-coverage guarantees.",
        ]
    )

    text, metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics=diagnostics,
        evidence_payload={"source_ids": recommendation.evidence_source_ids},
        validator_report=validator_report,
        generation_mode="ollama",
        client=client,
    )

    assert len(client.prompts) == 2
    assert "Your previous answer was rejected by the Validator" in client.prompts[1]
    assert metadata["final_answer_source"] == "llm_validated"
    assert metadata["answer_validation_status"] == "llm_repair_loop_accepted"
    assert metadata["llm_repair_loop_used"] is True
    assert metadata["llm_attempt_count"] == 2
    assert metadata["llm_attempts"][0]["status"] == "rejected"
    assert metadata["llm_attempts"][1]["status"] == "accepted"
    assert text.startswith("Based on your goal")
    assert "causal impact" not in text
    assert "conditional coverage" not in text
    assert "Evidence used:" in text


def test_repair_loop_returns_safe_failure_message_when_all_attempts_fail(monkeypatch) -> None:
    monkeypatch.setenv("AUTOSTATS_MAX_LLM_REPAIR_ATTEMPTS", "2")
    recommendation, diagnostics, validator_report = _approved_recommendation_bundle()
    client = _FakeLLMClient(
        [
            "This workflow proves causal impact.",
            "This workflow still proves causal impact and guarantees conditional coverage.",
        ]
    )

    text, metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics=diagnostics,
        evidence_payload={"source_ids": recommendation.evidence_source_ids},
        validator_report=validator_report,
        generation_mode="ollama",
        client=client,
    )

    assert len(client.prompts) == 2
    assert metadata["final_answer_source"] == "llm_failed_validation"
    assert metadata["final_answer_presented"] is False
    assert metadata["llm_attempt_count"] == 2
    assert metadata["llm_repair_loop_used"] is True
    assert metadata["llm_attempts"][0]["status"] == "rejected"
    assert metadata["llm_attempts"][1]["status"] == "rejected"
    assert "safely validated natural-language answer after 2 attempts" in text
    assert "Python workflow:" not in text
