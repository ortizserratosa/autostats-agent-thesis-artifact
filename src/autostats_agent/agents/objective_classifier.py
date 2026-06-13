"""Deterministic research objective classifier."""

from __future__ import annotations

import re

from autostats_agent.contracts import ObjectiveClassification


OBJECTIVES = [
    "prediction",
    "classical_inference",
    "causal_inference",
    "survival_analysis",
    "bayesian_modeling",
    "interpretable_ml",
    "calibrated_risk_prediction",
    "uncertainty_quantification",
    "conformal_prediction",
    "small_data_modeling",
    "high_dimensional_modeling",
    "tabular_ml",
    "time_series",
    "panel_data",
    "hierarchical_or_multilevel_modeling",
]


class ObjectiveClassifierAgent:
    """Classifies user modeling intent before model recommendations are allowed."""

    def classify(self, request: str, data_context: dict | None = None) -> ObjectiveClassification:
        data_context = data_context or {}
        text = f"{request} {' '.join(str(value) for value in data_context.values())}".lower()
        tags = self._tags(text)
        if not tags:
            tags = ["prediction"]
        if "prediction" not in tags and any(tag in tags for tag in ["conformal_prediction", "calibrated_risk_prediction"]):
            tags.insert(0, "prediction")
        if "tabular_ml" not in tags and any(word in text for word in ["tabular", "dataframe", "features", "columns"]):
            tags.append("tabular_ml")
        primary = self._primary(tags)
        return ObjectiveClassification(
            primary_objective=primary,
            objective_tags=sorted(set(tags), key=OBJECTIVES.index),
            required_diagnostics=self._required_diagnostics(tags),
            admissible_model_families=self._admissible_families(tags),
            forbidden_claims=self._forbidden_claims(tags),
            missing_information=self._missing_information(tags, text, data_context),
            confidence="high" if len(tags) <= 3 else "medium",
        )

    def _tags(self, text: str) -> list[str]:
        tags: list[str] = []
        keyword_map = {
            "causal_inference": ["causal", "treatment effect", "ate", "confound", "counterfactual", "intervention"],
            "survival_analysis": ["survival", "censored", "censoring", "time-to-event", "time to event", "hazard", "cox"],
            "bayesian_modeling": ["bayesian", "posterior", "prior", "mcmc", "credible interval"],
            "conformal_prediction": ["conformal", "coverage", "prediction interval", "prediction set"],
            "calibrated_risk_prediction": ["calibration", "calibrated", "risk score", "probability", "brier"],
            "classical_inference": ["p-value", "p value", "confidence interval", "coefficient", "standard error", "inference"],
            "interpretable_ml": ["interpretable", "explain", "explanation", "feature importance", "transparent", "gam"],
            "uncertainty_quantification": ["uncertainty", "interval", "coverage", "credible", "prediction interval"],
            "small_data_modeling": ["small data", "few samples", "low n", "limited sample"],
            "high_dimensional_modeling": ["high-dimensional", "high dimensional", "many predictors", "p >> n", "wide data"],
            "time_series": ["time series", "forecast", "temporal", "autoregressive"],
            "panel_data": ["panel", "fixed effects", "longitudinal"],
            "hierarchical_or_multilevel_modeling": ["hierarchical", "multilevel", "mixed effects", "random effects"],
            "tabular_ml": ["tabular", "structured data", "spreadsheet", "dataframe"],
            "prediction": ["predict", "prediction", "classify", "classification", "regression", "rmse", "mae", "auc"],
        }
        for objective in OBJECTIVES:
            if any(_contains_keyword(text, keyword) for keyword in keyword_map.get(objective, [])):
                tags.append(objective)
        return tags

    def _primary(self, tags: list[str]) -> str:
        priority = [
            "causal_inference",
            "survival_analysis",
            "conformal_prediction",
            "calibrated_risk_prediction",
            "classical_inference",
            "bayesian_modeling",
            "interpretable_ml",
            "prediction",
        ]
        for objective in priority:
            if objective in tags:
                return objective
        return tags[0]

    def _required_diagnostics(self, tags: list[str]) -> list[str]:
        diagnostics = set()
        if "prediction" in tags or "tabular_ml" in tags:
            diagnostics.update(["train_test_split", "cross_validation", "leakage_scan", "baseline_metrics"])
        if "classical_inference" in tags:
            diagnostics.update(["residual_diagnostics", "vif", "heteroscedasticity_test", "influence_diagnostics"])
        if "causal_inference" in tags:
            diagnostics.update(["estimand", "treatment", "outcome", "confounders", "overlap_positivity", "identification_assumptions"])
        if "survival_analysis" in tags:
            diagnostics.update(["duration_variable", "event_indicator", "censoring_summary", "proportional_hazards_check"])
        if "calibrated_risk_prediction" in tags:
            diagnostics.update(["brier_score", "calibration_curve", "log_loss", "threshold_analysis"])
        if "conformal_prediction" in tags:
            diagnostics.update(["calibration_split", "target_coverage", "empirical_coverage", "exchangeability_statement"])
        if "time_series" in tags:
            diagnostics.update(["time_ordered_split", "leakage_scan", "autocorrelation_diagnostics"])
        return sorted(diagnostics)

    def _admissible_families(self, tags: list[str]) -> list[str]:
        families = set()
        if "prediction" in tags or "tabular_ml" in tags:
            families.update(["regularized_linear_models", "tree_ensembles", "gbdt", "calibrated_classifiers"])
        if "classical_inference" in tags:
            families.update(["ols_with_diagnostics", "robust_linear_models", "glm_with_robust_covariance"])
        if "causal_inference" in tags:
            families.update(["matching_weighting", "doubly_robust_estimators", "causal_forests", "double_ml"])
        if "survival_analysis" in tags:
            families.update(["kaplan_meier", "cox_model", "parametric_survival", "survival_forests"])
        if "bayesian_modeling" in tags:
            families.update(["bayesian_regression", "hierarchical_bayesian_models", "posterior_predictive_workflow"])
        if "interpretable_ml" in tags:
            families.update(["gam", "sparse_regularized_models", "monotonic_gbdt", "model_inspection"])
        if "conformal_prediction" in tags:
            families.update(["split_conformal", "conformalized_quantile_regression"])
        return sorted(families or {"regularized_linear_models", "baseline_models"})

    def _forbidden_claims(self, tags: list[str]) -> list[str]:
        claims = set()
        if "prediction" in tags:
            claims.add("Do not make causal claims from predictive association alone.")
            claims.add("Do not report test performance after tuning on the test set.")
        if "classical_inference" in tags:
            claims.add("Do not use classical OLS inference under heteroscedasticity without robust covariance.")
            claims.add("Do not interpret coefficients as stable under severe multicollinearity.")
        if "causal_inference" in tags:
            claims.add("Do not claim treatment effects without identification assumptions.")
        if "survival_analysis" in tags:
            claims.add("Do not treat censored observations as ordinary missing labels or observed times.")
        if "conformal_prediction" in tags:
            claims.add("Do not claim conditional coverage without method-specific evidence.")
        return sorted(claims)

    def _missing_information(self, tags: list[str], text: str, data_context: dict) -> list[str]:
        missing = set()
        if "causal_inference" in tags:
            for field in ["treatment", "outcome", "confounders"]:
                if field not in data_context and field not in text:
                    missing.add(field)
        if "survival_analysis" in tags:
            for field in ["duration_variable", "event_indicator"]:
                if field not in data_context and field.replace("_", " ") not in text:
                    missing.add(field)
        if "conformal_prediction" in tags and "coverage" not in text and "target_coverage" not in data_context:
            missing.add("target_coverage")
        return sorted(missing)


def _contains_keyword(text: str, keyword: str) -> bool:
    if " " in keyword or "-" in keyword or ">" in keyword:
        return keyword in text
    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None
