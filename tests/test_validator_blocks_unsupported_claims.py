from __future__ import annotations

from autostats_agent.agents.validator import ValidatorAgent


def test_validator_blocks_unsupported_causal_language() -> None:
    review = ValidatorAgent().review_report_claims(
        "The model proves a causal treatment effect.",
        retrieved_source_ids=["sklearn_ridge_docs", "statsmodels_regression_diagnostics"],
        validator_approved=True,
    )
    assert review["approved"] is False
    assert any(item["claim"] == "causal language" for item in review["unsupported_claims_detected"])


def test_validator_blocks_false_validator_approval_claim() -> None:
    review = ValidatorAgent().review_report_claims(
        "The Validator approved this final recommendation.",
        retrieved_source_ids=["sklearn_ridge_docs"],
        validator_approved=False,
    )
    assert review["approved"] is False
    assert any(item["claim"] == "validator approval" for item in review["unsupported_claims_detected"])


def test_validator_blocks_unjustified_conditional_coverage() -> None:
    review = ValidatorAgent().review_report_claims(
        "This conformal model guarantees conditional coverage.",
        retrieved_source_ids=["mapie_docs", "angelopoulos_bates_conformal"],
        validator_approved=True,
    )
    assert review["approved"] is False
    assert any(item["claim"] == "conditional coverage" for item in review["unsupported_claims_detected"])


def test_validator_allows_guardrail_language_about_causality_and_conditional_coverage() -> None:
    review = ValidatorAgent().review_report_claims(
        "I would not make causal claims from this workflow, and I would not describe ordinary split conformal prediction as guaranteeing conditional coverage.",
        retrieved_source_ids=["mapie_docs", "angelopoulos_bates_conformal", "sklearn_ridge_docs"],
        validator_approved=True,
    )
    assert review["approved"] is True
    assert review["unsupported_claims_detected"] == []


def test_conformal_validator_requires_calibration_split() -> None:
    report = "This split conformal report states marginal coverage only."
    result = ValidatorAgent().validate_conformal(
        {
            "calibration_split_exists": False,
            "calibration_disjoint_from_training": True,
            "empirical_coverage_reported": True,
            "exchangeability_assumption_stated": True,
            "target_coverage": 0.9,
            "empirical_coverage": 0.91,
        },
        report,
    )
    assert result["approved"] is False
    assert any(item["issue"] == "calibration_split_exists" for item in result["blocking_issues"])


def test_conformal_validator_allows_marginal_coverage_language() -> None:
    report = "This split conformal report states marginal coverage only; no subgroup-specific guarantee is asserted."
    result = ValidatorAgent().validate_conformal(
        {
            "calibration_split_exists": True,
            "calibration_disjoint_from_training": True,
            "empirical_coverage_reported": True,
            "exchangeability_assumption_stated": True,
            "conditional_coverage_supported": False,
            "target_coverage": 0.9,
            "empirical_coverage": 0.91,
        },
        report,
    )
    assert result["approved"] is True
