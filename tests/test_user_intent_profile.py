from __future__ import annotations

from autostats_agent.agents.user_intent import UserIntentAgent, heuristic_intent_profile
from autostats_agent.llm.base import LLMResponse


class _FakeClient:
    provider = "ollama"
    model = "deepseek-r1:32b"

    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, *_args, **_kwargs) -> LLMResponse:
        return LLMResponse(text=self.text, provider=self.provider, model=self.model, metadata={"provider_status": "provider_success"})


def test_heuristic_intent_profile_is_rich_not_single_label() -> None:
    profile = heuristic_intent_profile(
        "I need an explainable model for a non-technical manager. I prefer R and need 90 percent prediction intervals."
    )

    assert profile.interpretability_priority == "high"
    assert profile.uncertainty_priority == "high"
    assert profile.software_preference == "r"
    assert profile.audience == "nontechnical"
    assert profile.free_text_intent_summary
    assert "prediction_intervals" in profile.requested_outputs
    assert profile.compact_style_label
    assert not hasattr(profile, "recommended_model")


def test_llm_intent_rejects_concrete_model_recommendation_and_falls_back() -> None:
    client = _FakeClient('{"recommended_model": "linear regression", "performance_priority": "high"}')

    profile, metadata = UserIntentAgent().extract(
        "I want the most accurate model.",
        client=client,
        advisor_provider_requested="ollama",
        advisor_model_requested="deepseek-r1:32b",
    )

    assert profile.extraction_method == "heuristic_fallback"
    assert metadata["intent_extraction_method"] == "heuristic_fallback"
    assert any("intent_extraction_fallback" in warning for warning in profile.schema_warnings)
    assert not hasattr(profile, "recommended_model")


def test_llm_intent_recovers_last_json_object_without_exposing_reasoning() -> None:
    client = _FakeClient(
        '<think>hidden</think>\nnotes\n{"performance_priority": "low"}\n'
        '{"original_request": "Need intervals", "task_goal": "prediction", "free_text_intent_summary": "Needs uncertainty.", '
        '"performance_priority": "medium", "interpretability_priority": "medium", "robustness_priority": "medium", '
        '"simplicity_priority": "medium", "uncertainty_priority": "high", "software_preference": "no_preference", '
        '"audience": "mixed", "risk_tolerance": "medium", "requested_outputs": ["prediction_intervals"], '
        '"constraints_preferences": [], "negative_preferences": [], "ambiguities": [], "evidence_needed": ["conformal"], '
        '"inferred_recommendation_style": "interval-aware", "compact_style_label": "general", '
        '"confidence": 0.8, "clarification_needed": false, "clarification_reason": null}'
    )

    profile, metadata = UserIntentAgent().extract("Need intervals", client=client)

    assert profile.extraction_method == "llm_json_recovered"
    assert profile.uncertainty_priority == "high"
    assert metadata["advisor_model_used"] == "deepseek-r1:32b"
