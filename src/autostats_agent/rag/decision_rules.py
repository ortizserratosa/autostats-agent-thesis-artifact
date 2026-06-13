"""Evidence-backed deterministic decision rules for the MVP."""

from __future__ import annotations

from autostats_agent.contracts import DecisionRule


RULES: list[DecisionRule] = [
    DecisionRule(
        rule_id="multicollinearity_vif_regularization",
        trigger="High pairwise correlation, high VIF, or high condition number among predictors.",
        recommended_action="Report coefficient instability; prefer prediction-focused interpretation and consider ridge, lasso, elastic net, PCA, or removing redundant predictors.",
        forbidden_action="Do not interpret individual OLS coefficients as stable mechanistic or causal effects without addressing collinearity.",
        required_diagnostics=["correlation_matrix", "vif", "condition_number"],
        source_ids=[
            "islr",
            "esl",
            "statsmodels_influence",
            "ridge_hoerl_kennard",
            "elastic_net_zou_hastie",
            "sklearn_ridge_docs",
            "r_glmnet_docs",
        ],
        strength="high",
        methodology_tags=["multicollinearity", "regularization", "regression_diagnostics"],
    ),
    DecisionRule(
        rule_id="heteroscedasticity_robust_se",
        trigger="Residual variance changes with fitted values or a Breusch-Pagan style test rejects homoscedasticity.",
        recommended_action="Report heteroscedasticity and use heteroskedasticity-consistent covariance for inference; avoid relying on classical OLS standard errors.",
        forbidden_action="Do not present classical OLS p-values or confidence intervals as reliable when heteroscedasticity is detected.",
        required_diagnostics=["breusch_pagan", "residuals_vs_fitted", "robust_covariance"],
        source_ids=["white_hc_covariance", "breusch_pagan_test", "long_ervin_hc_se", "statsmodels_regression_diagnostics"],
        strength="high",
        methodology_tags=["heteroscedasticity", "robust_inference", "regression_diagnostics"],
    ),
    DecisionRule(
        rule_id="outlier_influence_block_unqualified_ols",
        trigger="Large Cook's distance, high leverage, or vertical outliers are present.",
        recommended_action="Quantify influence, inspect sensitivity, and avoid unqualified conclusions driven by influential observations.",
        forbidden_action="Do not treat an OLS fit as stable if influential observations materially affect it and no sensitivity analysis is reported.",
        required_diagnostics=["cooks_distance", "leverage", "residual_outliers"],
        source_ids=["cook_distance", "statsmodels_influence", "companion_applied_regression", "vif_belsley"],
        strength="high",
        methodology_tags=["outliers", "influence", "regression_diagnostics"],
    ),
    DecisionRule(
        rule_id="cross_validation_and_leakage_prevention",
        trigger="Model comparison, preprocessing, or feature engineering is performed before a train/test split or includes target-derived features.",
        recommended_action="Use split-aware preprocessing pipelines, nested validation for model selection when needed, and explicitly remove target leakage features.",
        forbidden_action="Do not report validation metrics from features derived from the target or from preprocessing fit on the full dataset.",
        required_diagnostics=["train_test_split", "cross_validation", "leakage_scan", "pipeline_boundaries"],
        source_ids=["sklearn_model_selection", "leakage_kaufman", "leakage_reproducibility_kapoor", "nested_cv_varma_simon"],
        strength="high",
        methodology_tags=["cross_validation", "leakage", "model_selection"],
    ),
    DecisionRule(
        rule_id="classification_metrics_calibration",
        trigger="A classification model emits probabilities, uses imbalanced data, or is assessed only with accuracy.",
        recommended_action="Select metrics aligned with class balance and decision costs; assess probability calibration when probabilities are used.",
        forbidden_action="Do not rely on accuracy alone for imbalanced classification or use uncalibrated probabilities for probabilistic decisions.",
        required_diagnostics=["confusion_matrix", "roc_auc_or_pr_auc", "brier_score", "calibration_curve"],
        source_ids=[
            "sklearn_docs",
            "sklearn_calibration_docs",
            "roc_fawcett",
            "precision_recall_davis_goadrich",
            "brier_score",
            "calibration_van_calster",
        ],
        strength="high",
        methodology_tags=["classification_metrics", "calibration"],
    ),
    DecisionRule(
        rule_id="nonparametric_gam_selection",
        trigger="Residual diagnostics show systematic nonlinear structure not captured by a linear model.",
        recommended_action="Compare a simple nonlinear model such as splines, GAM, tree ensembles, or Gaussian processes using split-aware validation.",
        forbidden_action="Do not claim a linear functional form is adequate when residual diagnostics show repeatable nonlinear structure.",
        required_diagnostics=["residuals_vs_predictors", "cross_validation", "partial_dependence_or_smooth_terms"],
        source_ids=["gam_hastie_tibshirani", "wood_gam", "statsmodels_gam", "pygam_docs", "gpml"],
        strength="medium",
        methodology_tags=["gam", "nonparametric", "model_selection"],
    ),
    DecisionRule(
        rule_id="survival_model_selection",
        trigger="Outcome is time-to-event with censoring.",
        recommended_action="Use survival-specific models and metrics such as Cox models, Kaplan-Meier estimates, concordance, and time-dependent AUC.",
        forbidden_action="Do not reduce censored time-to-event outcomes to ordinary regression/classification without justification.",
        required_diagnostics=["censoring_summary", "proportional_hazards_check", "concordance_index"],
        source_ids=[
            "cox_life_tables",
            "kaplan_meier",
            "therneau_grambsch",
            "scikit_survival_docs",
            "lifelines_docs",
            "r_survival_docs",
        ],
        strength="high",
        methodology_tags=["survival_analysis", "metrics"],
    ),
    DecisionRule(
        rule_id="conformal_uncertainty",
        trigger="Prediction intervals or distribution-free uncertainty guarantees are required.",
        recommended_action="Use split conformal or conformalized quantile regression under exchangeability assumptions and report coverage limitations.",
        forbidden_action="Do not present point predictions as sufficient when decision context requires interval uncertainty.",
        required_diagnostics=["calibration_split", "coverage", "interval_width", "exchangeability_assessment"],
        source_ids=["shafer_vovk_conformal_tutorial", "angelopoulos_bates_conformal", "cqr", "mapie_docs"],
        strength="high",
        methodology_tags=["conformal_prediction", "uncertainty"],
    ),
    DecisionRule(
        rule_id="tabular_model_hierarchy",
        trigger="A supervised tabular prediction task is being modeled.",
        recommended_action="Start with simple and regularized baselines; move to tree/GBDT models when validation improvement justifies complexity; reserve deep tabular models for strong evidence.",
        forbidden_action="Do not propose a complex model when a simpler baseline is statistically comparable or when validation evidence is weak.",
        required_diagnostics=["baseline_metrics", "regularized_metrics", "tree_metrics", "cross_validation", "generalization_gap"],
        source_ids=["islr", "applied_predictive_modeling", "gbdt_vs_dl_tabular", "random_forests_breiman", "lightgbm_docs"],
        strength="high",
        methodology_tags=["tabular_ml", "model_selection", "overfitting"],
    ),
    DecisionRule(
        rule_id="reproducibility_and_reporting",
        trigger="A model recommendation is made from empirical analysis.",
        recommended_action="Persist seeds, metrics, diagnostics, source identifiers, and validation decisions in machine-readable artifacts.",
        forbidden_action="Do not provide a final recommendation without reproducible artifacts and traceable evidence identifiers.",
        required_diagnostics=["random_seed", "metrics_json", "validator_report", "rag_source_ids"],
        source_ids=["reproducible_research_peng", "hidden_technical_debt", "mlflow_docs", "dvc_docs"],
        strength="high",
        methodology_tags=["reproducibility", "reporting"],
    ),
]


def all_rules() -> list[DecisionRule]:
    return list(RULES)


def rules_for_query(query: str) -> list[DecisionRule]:
    query_terms = set(query.lower().replace("-", " ").split())
    selected: list[DecisionRule] = []
    for rule in RULES:
        searchable = " ".join(
            [
                rule.rule_id,
                rule.trigger,
                rule.recommended_action,
                " ".join(rule.methodology_tags),
                " ".join(rule.required_diagnostics),
            ]
        ).lower()
        if any(term in searchable for term in query_terms):
            selected.append(rule)
    return selected or RULES[:3]
