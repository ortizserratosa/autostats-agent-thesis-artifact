from __future__ import annotations

from pathlib import Path
import sys

import pytest
import yaml

from autostats_agent.evidence.rules import evidence_rules_for_query
from autostats_agent.rag.retriever import Retriever


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inspect_model_documentation_coverage import build_coverage_report


MAPPING_PATH = ROOT / "data" / "model_knowledge" / "source_to_model_family_map.yaml"


def _mapping_sources() -> dict:
    payload = yaml.safe_load(MAPPING_PATH.read_text(encoding="utf-8"))
    return payload["sources"]


@pytest.mark.parametrize(
    ("query", "expected_sources", "expected_family", "expected_ecosystems"),
    [
        (
            "Which model should I use for tabular regression with multicollinearity?",
            {"sklearn_ridge_docs", "sklearn_ridgecv_docs", "sklearn_linear_model_user_guide", "r_glmnet_docs"},
            "regularized_linear_models",
            {"python", "r"},
        ),
        (
            "Which library should I use for regularized regression in Python and R?",
            {"sklearn_ridge_docs", "sklearn_elasticnetcv_docs", "r_glmnet_docs", "sklearn_linear_model_user_guide"},
            "regularized_linear_models",
            {"python", "r"},
        ),
        (
            "What should I use for nonlinear tabular prediction with gradient boosting or random forests?",
            {"sklearn_ensemble_user_guide", "xgboost_docs", "lightgbm_docs", "catboost_docs", "gbdt_vs_dl_tabular"},
            "tree_based_ensembles",
            {"python", "r", "general"},
        ),
        (
            "What should I use for classical inference with heteroscedasticity and robust HC3 standard errors?",
            {"statsmodels_robust_covariance_docs", "statsmodels_regression_diagnostics", "r_sandwich_docs", "r_lmtest_docs"},
            "linear_models_classical_inference",
            {"python", "r"},
        ),
        (
            "What should I use for logistic regression classification in Python?",
            {"sklearn_logistic_regression_api_docs", "statsmodels_logit_docs", "statsmodels_glm_docs", "sklearn_linear_model_user_guide"},
            "linear_models_classical_inference",
            {"python"},
        ),
        (
            "What should I use for right-censored survival data with duration and event indicator?",
            {"lifelines_docs", "scikit_survival_docs", "r_survival_docs", "r_survival_vignettes"},
            "survival_analysis",
            {"python", "r"},
        ),
        (
            "What should I use for causal effect estimation with treatment outcome confounders and balance diagnostics?",
            {"dowhy_docs", "econml_docs", "doubleml_docs", "r_matchit_docs", "r_weightit_docs", "causal_mixtape_open_text"},
            "causal_inference",
            {"python", "r", "python_r", "general"},
        ),
        (
            "What should I use for Bayesian regression with posterior diagnostics?",
            {"pymc_docs", "arviz_docs", "bambi_docs", "brms_docs", "stan_user_guide"},
            "bayesian_modeling",
            {"python", "r", "stan"},
        ),
        (
            "What should I use for forecasting time series with temporal validation?",
            {"fpp3_open_textbook", "statsmodels_arima_docs", "statsmodels_statespace_docs", "sktime_docs", "r_forecast_docs"},
            "time_series_forecasting",
            {"python", "r", "general"},
        ),
        (
            "What should I use for conformal prediction intervals and empirical coverage?",
            {"mapie_docs", "mapie_regression_docs", "angelopoulos_bates_conformal", "r_conformal_inference_docs"},
            "conformal_prediction_uncertainty",
            {"python", "r", "general"},
        ),
        (
            "What should I use for interpretable nonlinear effects with GAM splines and feature importance caveats?",
            {"r_mgcv_docs", "r_mgcv_vignettes", "sklearn_spline_transformer_docs", "sklearn_inspection_docs", "molnar_iml"},
            "interpretability_explainable_ml",
            {"python", "r", "general"},
        ),
        (
            "What should I use for panel fixed effects in R?",
            {"r_fixest_docs", "r_plm_vignette"},
            "panel_fixed_effects",
            {"r"},
        ),
        (
            "What should I use for mixed effects models with grouped observations?",
            {"statsmodels_mixedlm_docs", "r_lme4_docs", "brms_docs", "bambi_docs"},
            "mixed_effects_models",
            {"python", "r"},
        ),
    ],
)
def test_model_documentation_queries_retrieve_mapped_sources(
    query: str,
    expected_sources: set[str],
    expected_family: str,
    expected_ecosystems: set[str],
) -> None:
    results = Retriever().query(query, top_k=20)
    source_ids = {chunk.source_id for chunk in results}
    hit_ids = source_ids & expected_sources

    assert hit_ids, f"Retrieved sources did not include expected group for query: {query}"

    mapping = _mapping_sources()
    assert any(expected_family in mapping[source_id]["model_families"] for source_id in hit_ids)
    assert {chunk.software_ecosystem for chunk in results if chunk.source_id in hit_ids} & expected_ecosystems


def test_model_documentation_coverage_report_has_tier1_and_tier2_support() -> None:
    report = build_coverage_report()

    assert report["tier1"]["covered_count"] == report["tier1"]["family_count"]
    assert report["tier1"]["missing_families"] == []
    assert report["tier1"]["missing_text_grounded_families"] == []
    assert report["tier2"]["registered_count"] == report["tier2"]["family_count"]
    assert report["software"]["covered_software_count"] >= 40


def test_recommendation_rule_fragments_remain_available_for_core_queries() -> None:
    checks = {
        "multicollinearity ridge vif": ("multicollinearity_vif_regularization", "Do not interpret individual OLS coefficients"),
        "heteroscedasticity robust covariance HC3": ("heteroscedasticity_robust_se", "classical OLS p-values"),
        "conformal prediction calibration exchangeability": ("conformal_uncertainty", "exchangeability"),
        "right-censored survival ordinary regression": ("survival_model_selection", "ordinary regression"),
    }

    retriever = Retriever()
    for query, (rule_id, expected_fragment) in checks.items():
        rules = evidence_rules_for_query(query, retriever.query(query, top_k=20))
        rule = next(item for item in rules if item.rule_id == rule_id)
        combined = " ".join([rule.recommended_action, rule.forbidden_action or ""])
        assert expected_fragment in combined
