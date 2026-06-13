"""Python/R software recommendation layer."""

from __future__ import annotations

from autostats_agent.contracts import ObjectiveClassification, SoftwareRecommendation


class SoftwareRecommenderAgent:
    """Maps objective and method family to grounded Python/R workflows."""

    def recommend(
        self,
        objective: str | ObjectiveClassification,
        method_family: str | None = None,
        diagnostics: dict | None = None,
    ) -> list[SoftwareRecommendation]:
        diagnostics = diagnostics or {}
        if isinstance(objective, ObjectiveClassification):
            tags = objective.objective_tags
            primary = objective.primary_objective
        else:
            primary = objective
            tags = [objective]
        method_family = method_family or self._default_family(primary, tags, diagnostics)
        recommendations = []
        for key in self._keys(primary, tags, method_family, diagnostics):
            recommendations.append(self._recommendation_for_key(key, primary))
        return recommendations

    def _keys(self, primary: str, tags: list[str], method_family: str, diagnostics: dict) -> list[str]:
        keys = []
        if diagnostics.get("max_vif", 0) > 10 or "regularized" in method_family or "high_dimensional_modeling" in tags:
            keys.append("multicollinearity_prediction")
        if diagnostics.get("breusch_pagan_pvalue", 1.0) < 0.05 or primary == "classical_inference":
            keys.append("heteroscedasticity_inference")
        if "survival_analysis" in tags or primary == "survival_analysis":
            keys.append("survival_analysis")
        if "conformal_prediction" in tags or primary == "conformal_prediction":
            keys.append("conformal_prediction")
        if "causal_inference" in tags or primary == "causal_inference":
            keys.append("causal_inference")
        if "bayesian_modeling" in tags or primary == "bayesian_modeling":
            keys.append("bayesian_modeling")
        if not keys:
            keys.append("tabular_prediction")
        return keys

    def _default_family(self, primary: str, tags: list[str], diagnostics: dict) -> str:
        if diagnostics.get("max_vif", 0) > 10:
            return "regularized_linear_model"
        if primary == "survival_analysis":
            return "survival_model"
        if primary == "conformal_prediction":
            return "conformal_wrapper"
        if primary == "classical_inference":
            return "robust_linear_model"
        if primary == "causal_inference":
            return "causal_estimator"
        if primary == "bayesian_modeling":
            return "bayesian_regression"
        return "tabular_prediction_baseline"

    def _recommendation_for_key(self, key: str, objective: str) -> SoftwareRecommendation:
        table = {
            "multicollinearity_prediction": SoftwareRecommendation(
                objective=objective,
                method_family="regularized_linear_model",
                primary_python_tools=["scikit-learn Pipeline", "StandardScaler", "RidgeCV", "ElasticNetCV"],
                primary_r_tools=["glmnet", "tidymodels workflows"],
                recommended_default="Python: scikit-learn Pipeline + StandardScaler + RidgeCV for the MVP demo.",
                implementation_notes=[
                    "Fit preprocessing inside the cross-validation pipeline.",
                    "Report selected alpha and validation metrics.",
                ],
                caveats=[
                    "Do not interpret individual coefficients causally or mechanistically without identification and stability checks.",
                    "Ridge may be recommended for stability even when predictive improvement over OLS is marginal.",
                ],
                evidence_source_ids=["sklearn_ridge_docs", "ridge_hoerl_kennard", "elastic_net_zou_hastie", "r_glmnet_docs"],
            ),
            "heteroscedasticity_inference": SoftwareRecommendation(
                objective=objective,
                method_family="robust_linear_inference",
                primary_python_tools=["statsmodels OLS", "cov_type='HC3'", "OLSInfluence"],
                primary_r_tools=["lm", "sandwich", "lmtest", "fixest"],
                recommended_default="Python: statsmodels OLS with HC3 robust covariance when classical inference is needed.",
                implementation_notes=[
                    "Run residual and influence diagnostics before inference.",
                    "Report robust standard errors when heteroscedasticity is detected.",
                ],
                caveats=[
                    "Robust covariance does not fix omitted-variable bias, misspecification, multicollinearity, or influential observations.",
                ],
                evidence_source_ids=["statsmodels_regression_diagnostics", "white_hc_covariance", "r_sandwich_docs", "r_lmtest_docs"],
            ),
            "survival_analysis": SoftwareRecommendation(
                objective=objective,
                method_family="survival_model",
                primary_python_tools=["lifelines", "scikit-survival"],
                primary_r_tools=["survival", "rms", "flexsurv"],
                recommended_default="R: survival for mature classical workflows; Python: lifelines for Python-first MVP workflows.",
                implementation_notes=[
                    "Create duration and event indicator variables.",
                    "Use survival-specific metrics and check proportional hazards for Cox models.",
                ],
                caveats=["Do not use ordinary regression on censored event times."],
                evidence_source_ids=["lifelines_docs", "scikit_survival_docs", "r_survival_docs", "r_flexsurv_docs"],
            ),
            "conformal_prediction": SoftwareRecommendation(
                objective=objective,
                method_family="conformal_wrapper",
                primary_python_tools=["MAPIE", "custom split conformal wrapper", "crepes"],
                primary_r_tools=["conformalInference"],
                recommended_default="Python: MAPIE or a simple split conformal wrapper for prediction intervals.",
                implementation_notes=[
                    "Keep calibration data separate from model fitting/tuning.",
                    "Report target coverage, empirical coverage, and interval width.",
                ],
                caveats=["State exchangeability assumptions; do not claim conditional coverage without stronger evidence."],
                evidence_source_ids=["mapie_docs", "angelopoulos_bates_conformal", "cqr", "r_conformal_inference_docs"],
            ),
            "causal_inference": SoftwareRecommendation(
                objective=objective,
                method_family="causal_estimator",
                primary_python_tools=["DoWhy", "EconML", "DoubleML"],
                primary_r_tools=["MatchIt", "WeightIt", "cobalt", "grf", "fixest"],
                recommended_default="Start with an identification narrative/DAG, then choose DoWhy/EconML or MatchIt/WeightIt/grf based on estimand.",
                implementation_notes=[
                    "Define treatment, outcome, estimand, confounders, and overlap diagnostics.",
                    "Separate identification assumptions from estimation algorithms.",
                ],
                caveats=["Do not claim treatment effects from predictive association alone."],
                evidence_source_ids=["dowhy_docs", "econml_docs", "doubleml_docs", "r_matchit_docs", "r_weightit_docs", "r_cobalt_docs"],
            ),
            "bayesian_modeling": SoftwareRecommendation(
                objective=objective,
                method_family="bayesian_workflow",
                primary_python_tools=["PyMC", "ArviZ", "Bambi"],
                primary_r_tools=["brms", "rstanarm", "Stan"],
                recommended_default="Python: PyMC + ArviZ for explicit Bayesian workflows; R: brms for formula-based Bayesian regression.",
                implementation_notes=[
                    "Report priors, posterior diagnostics, posterior predictive checks, and convergence diagnostics.",
                ],
                caveats=["Bayesian credible intervals are conditional on model and prior assumptions."],
                evidence_source_ids=["pymc_docs", "arviz_docs", "bambi_docs", "stan_user_guide", "brms_docs", "rstanarm_docs"],
            ),
            "tabular_prediction": SoftwareRecommendation(
                objective=objective,
                method_family="tabular_prediction_baseline",
                primary_python_tools=["scikit-learn Pipeline", "RidgeCV/ElasticNetCV", "RandomForestRegressor", "HistGradientBoosting"],
                primary_r_tools=["tidymodels", "caret", "glmnet", "ranger", "xgboost"],
                recommended_default="Start with scikit-learn baselines and only escalate to tree/GBDT models when validation justifies complexity.",
                implementation_notes=["Use split-aware preprocessing and cross-validation."],
                caveats=["Do not recommend complex tabular models when simpler baselines are statistically comparable."],
                evidence_source_ids=["sklearn_model_selection", "applied_predictive_modeling", "gbdt_vs_dl_tabular"],
            ),
        }
        return table[key]
