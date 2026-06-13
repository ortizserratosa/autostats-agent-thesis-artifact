from __future__ import annotations

from autostats_agent.evidence.rules import evidence_rules_for_query
from autostats_agent.rag.retriever import Retriever


def _ids(query: str) -> set[str]:
    return {chunk.source_id for chunk in Retriever().query(query, top_k=10)}


def test_multicollinearity_retrieval_and_rule() -> None:
    query = "What should I do under severe multicollinearity VIF ridge elastic net?"
    source_ids = _ids(query)
    assert {"sklearn_ridge_docs", "ridge_hoerl_kennard", "elastic_net_zou_hastie"} & source_ids
    rules = evidence_rules_for_query(query, Retriever().query(query, top_k=10))
    rule = next(item for item in rules if item.rule_id == "multicollinearity_vif_regularization")
    assert "Do not interpret individual OLS coefficients" in (rule.forbidden_action or "")
    assert rule.evidence_status in {"mixed", "text_grounded", "metadata_only"}


def test_heteroscedasticity_retrieval_and_rule() -> None:
    query = "Can I use classical OLS p-values under heteroscedasticity robust covariance HC3?"
    source_ids = _ids(query)
    assert {"statsmodels_regression_diagnostics", "white_hc_covariance", "breusch_pagan_test"} & source_ids
    rules = evidence_rules_for_query(query, Retriever().query(query, top_k=10))
    rule = next(item for item in rules if item.rule_id == "heteroscedasticity_robust_se")
    assert "classical OLS p-values" in (rule.forbidden_action or "")
    assert "HC3" in " ".join(rule.software_recommendations)


def test_leakage_retrieval_and_rule() -> None:
    query = "How do I prevent leakage when using cross-validation pipelines and preprocessing?"
    source_ids = _ids(query)
    assert {"sklearn_model_selection", "leakage_kaufman", "nested_cv_varma_simon"} & source_ids
    rules = evidence_rules_for_query(query, Retriever().query(query, top_k=10))
    rule = next(item for item in rules if item.rule_id == "cross_validation_and_leakage_prevention")
    assert "leakage_scan" in rule.required_diagnostics
    assert "Do not report validation metrics" in (rule.forbidden_action or "")


def test_conformal_prediction_retrieval_and_rule() -> None:
    query = "How should I generate prediction intervals with conformal prediction calibration exchangeability MAPIE?"
    source_ids = _ids(query)
    assert {"mapie_docs", "angelopoulos_bates_conformal", "shafer_vovk_conformal_tutorial"} & source_ids
    rules = evidence_rules_for_query(query, Retriever().query(query, top_k=10))
    rule = next(item for item in rules if item.rule_id == "conformal_uncertainty")
    assert "calibration_split" in rule.required_diagnostics
    assert "exchangeability" in rule.recommended_action


def test_survival_retrieval_and_rule() -> None:
    query = "What should I use for right-censored survival data Cox lifelines survival package?"
    source_ids = _ids(query)
    assert {"r_survival_docs", "lifelines_docs", "scikit_survival_docs", "cox_life_tables"} & source_ids
    rules = evidence_rules_for_query(query, Retriever().query(query, top_k=10))
    rule = next(item for item in rules if item.rule_id == "survival_model_selection")
    assert "censoring_summary" in rule.required_diagnostics
    assert "ordinary regression" in (rule.forbidden_action or "")


def test_llm_report_grounding_retrieval() -> None:
    query = "reproducible research citations provenance unsupported claims LLM report validator metadata DVC MLflow"
    results = Retriever().query(query, top_k=10)
    source_ids = {item.source_id for item in results}
    assert {"reproducible_research_peng", "hidden_technical_debt", "mlflow_docs", "dvc_docs"} & source_ids
