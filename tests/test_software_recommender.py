from __future__ import annotations

from autostats_agent.agents.objective_classifier import ObjectiveClassifierAgent
from autostats_agent.agents.software_recommender import SoftwareRecommenderAgent


def test_multicollinearity_prediction_recommends_python_and_r_regularization() -> None:
    classifier = ObjectiveClassifierAgent()
    objective = classifier.classify("Predict tabular regression outcomes with many predictors.")
    recommendations = SoftwareRecommenderAgent().recommend(objective, diagnostics={"max_vif": 42.0})
    first = recommendations[0]
    assert "RidgeCV" in first.primary_python_tools
    assert "glmnet" in first.primary_r_tools
    assert "sklearn_ridge_docs" in first.evidence_source_ids
    assert any("coefficients" in caveat for caveat in first.caveats)


def test_heteroscedasticity_inference_recommends_robust_covariance() -> None:
    objective = ObjectiveClassifierAgent().classify("I need coefficient p-values and confidence intervals.")
    recommendations = SoftwareRecommenderAgent().recommend(objective, diagnostics={"breusch_pagan_pvalue": 0.01})
    joined = " ".join(tool for rec in recommendations for tool in rec.primary_python_tools)
    assert "statsmodels OLS" in joined
    assert any("sandwich" in tool for rec in recommendations for tool in rec.primary_r_tools)


def test_survival_recommender_uses_survival_specific_tools() -> None:
    objective = ObjectiveClassifierAgent().classify("Analyze right-censored survival data with Cox models.")
    recommendations = SoftwareRecommenderAgent().recommend(objective)
    first = recommendations[0]
    assert "lifelines" in first.primary_python_tools
    assert "survival" in first.primary_r_tools
    assert any("ordinary regression" in caveat for caveat in first.caveats)


def test_conformal_recommender_mentions_mapie_and_calibration() -> None:
    objective = ObjectiveClassifierAgent().classify("Need conformal prediction intervals with 90 percent coverage.")
    recommendations = SoftwareRecommenderAgent().recommend(objective)
    first = recommendations[0]
    assert "MAPIE" in first.primary_python_tools
    assert any("calibration" in note for note in first.implementation_notes)
    assert "mapie_docs" in first.evidence_source_ids
