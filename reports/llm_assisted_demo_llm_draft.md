# Deterministic Scientific Report Draft

Final recommendation candidate: `ridge`.

Ridge is recommended only as a conservative Validator-approved model under severe multicollinearity and after leakage exclusion. It does not strongly dominate OLS predictively; any improvement in test RMSE should be described as marginal unless the metrics show otherwise.

## Diagnostics

- Max VIF: 359.774733805003
- Breusch-Pagan p-value: 0.03998828842486466
- Leakage candidates: ['leakage_proxy']

## Evidence

Retrieved source ids: applied_predictive_modeling, breusch_pagan_test, brier_score, calibration_van_calster, companion_applied_regression, cook_distance, cox_life_tables, dvc_docs, elastic_net_zou_hastie, esl, gam_hastie_tibshirani, gbdt_vs_dl_tabular, gpml, hidden_technical_debt, islr, kaplan_meier, leakage_kaufman, leakage_reproducibility_kapoor, lifelines_docs, lightgbm_docs, long_ervin_hc_se, mlflow_docs, nested_cv_varma_simon, precision_recall_davis_goadrich, pygam_docs, r_glmnet_docs, r_survival_docs, random_forests_breiman, reproducible_research_peng, ridge_hoerl_kennard, roc_fawcett, scikit_survival_docs, sklearn_calibration_docs, sklearn_docs, sklearn_model_selection, sklearn_ridge_docs, statsmodels_gam, statsmodels_influence, statsmodels_regression_diagnostics, therneau_grambsch, vif_belsley, white_hc_covariance, wood_gam

## Blocked Claims

- leaky_linear: Target-derived or suspiciously target-correlated features detected.
- ols_baseline_coefficient_interpretation: Severe multicollinearity makes individual OLS coefficient interpretation unstable.
- classical_ols_inference: Heteroscedasticity invalidates classical OLS standard errors.
- unqualified_ols_summary: Influential observations are present.
- random_forest: Model is too flexible for an unqualified MVP recommendation.

## Limitations

- The deterministic Validator, not the LLM, decides approval.
- Metadata-only sources should not be described as passage-grounded evidence.