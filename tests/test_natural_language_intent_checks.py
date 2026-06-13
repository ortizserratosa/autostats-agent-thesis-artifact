from __future__ import annotations

from scripts.run_natural_language_intent_checks import evaluate_expectation


def test_natural_language_intent_check_accepts_rich_expected_behavior() -> None:
    row = {
        "parsed_user_intent_profile": {
            "performance_priority": "high",
            "robustness_priority": "high",
            "negative_preferences": ["Avoid a black-box model unless the predictive gain is substantial."],
        },
        "recommendation_decision": {
            "advisor_recommended_model": "regularized_linear_models",
            "trade_offs": ["Executor winner differs from reportable baseline."],
        },
        "evidence_ids": ["sklearn_ridgecv_docs"],
        "expected": {
            "performance_priority": "high",
            "robustness_priority": "high",
            "negative_preference_contains": "black",
            "tradeoffs_present": True,
        },
    }

    matched, notes = evaluate_expectation(row)

    assert matched is True
    assert notes == ["Expectation matched."]


def test_natural_language_intent_check_flags_missing_tradeoffs() -> None:
    row = {
        "parsed_user_intent_profile": {"robustness_priority": "high"},
        "recommendation_decision": {"advisor_recommended_model": "regularized_linear_models", "trade_offs": []},
        "evidence_ids": ["sklearn_ridgecv_docs"],
        "expected": {"robustness_priority": "high", "tradeoffs_present": True},
    }

    matched, notes = evaluate_expectation(row)

    assert matched is False
    assert any("trade-offs" in note for note in notes)
