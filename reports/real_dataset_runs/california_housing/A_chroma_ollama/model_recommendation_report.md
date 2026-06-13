# Model Recommendation Report

## 1. Objective Interpretation

Interpreted objectives: `prediction`, `conformal_prediction`, `tabular_ml`. Problem type: `regression`. Workflow ready: `True`.

## 2. User Intent Profile

Summary: The user wants to perform a regression analysis to predict median house value (in hundreds of thousands) using available predictors. They are interested in comparing the performance of linear and nonlinear regression models, assessing model diagnostics, and generating prediction intervals to quantify uncertainty around predictions.
Priorities: performance `high`, interpretability `medium`, robustness `medium`, simplicity `medium`, uncertainty `high`.
Context: software `no_preference`, audience `technical`, risk tolerance `medium`.
Requested outputs: `90% prediction intervals for med_house_value_100k`, `Comparison of linear and nonlinear regression models`, `Model diagnostics (e.g., goodness-of-fit, residual analysis)`.
Constraints/preferences: `Computational efficiency`, `Data quality considerations`.
Negative preferences: `Black-box models without interpretability`, `Overly complex models without clear benefits`.
Ambiguities: `Unclear whether cross-validation or other validation techniques are required for model comparison.`, `Unclear whether the prediction intervals should be frequentist or Bayesian.`.
Extraction method: `llm_json_recovered`.

## 3. Recommendation Decision

Executor-selected model: `hist_gradient_boosting` via `test_rmse`.
Advisor-recommended model/workflow: `hist_gradient_boosting` / `python_hist_gradient_boosting_with_conformal_intervals`.
Performance candidate: `hist_gradient_boosting`. Interpretable baseline: `lasso`. Nonlinear benchmark: `hist_gradient_boosting`.
Decision method: `llm_json_recovered`. Confidence: `0.85`.
Trade-offs:
- The deterministic executor selected `hist_gradient_boosting` from the bounded candidate set using held-out metrics.
- The best nonlinear candidate should be compared against the interpretable baseline `lasso`; the observed RMSE improvement is about 36.1% when both metrics are available.
- The user's performance priority gives extra weight to the empirical winner when the predictive gain is material.
- Prediction intervals must be reported as split-conformal marginal intervals with empirical coverage and width.
Diagnostic constraints:
- High collinearity limits stable individual coefficient interpretation.
- Heteroscedasticity requires robust inference caveats for linear-model claims.

## 4. Primary Recommendation

Primary family: `hist_gradient_boosting`. Methods: `HistGradientBoostingRegressor`. Strength: `high`. Validator status: `approved`.

## 5. Why This Is Recommended

- The advisor selected HistGradientBoostingRegressor as the primary path after combining the user's intent with executor metrics, diagnostics, intervals, and retrieved evidence.
- The deterministic executor selected `hist_gradient_boosting` from the bounded candidate set using held-out metrics.
- The best nonlinear candidate should be compared against the interpretable baseline `lasso`; the observed RMSE improvement is about 36.1% when both metrics are available.
- The user's performance priority gives extra weight to the empirical winner when the predictive gain is material.
- Use a split-aware scikit-learn or tidymodels pipeline before comparing model families.
- RidgeCV and ElasticNetCV are conservative MVP defaults for tabular regression because penalty selection is cross-validated.

## 6. Required Diagnostics

- train_test_split
- cross_validation
- split_aware_preprocessing
- leakage_scan
- baseline_metrics
- calibration_split
- target_coverage
- empirical_coverage
- interval_width
- exchangeability_statement

## 7. Python Workflow

Packages: `scikit-learn`, `MAPIE`.
- Keep preprocessing inside a split-aware scikit-learn Pipeline.
- Fit HistGradientBoostingRegressor as the performance candidate and compare it against RidgeCV or ElasticNetCV.
- Calibrate split conformal intervals on data disjoint from training.
- Report RMSE, R2, empirical coverage, and average interval width.
Workflow source IDs: `sklearn_hist_gradient_boosting_docs`, `sklearn_ensemble_user_guide`, `gbdt_vs_dl_tabular`, `sklearn_pipeline_docs`, `sklearn_model_selection`, `mapie_regression_docs`.
Caveats:
- Do not describe the nonlinear model as more interpretable than the regularized baseline.
- Do not tune or calibrate on the final test split.

## 8. R Workflow

Packages: `tidymodels`, `conformalInference`, `xgboost`.
- Use rsample/tidymodels-style resampling to keep preprocessing inside validation.
- Compare the nonlinear performance candidate against a glmnet ridge or elastic-net baseline.
- Report held-out metrics and split-conformal interval behavior.
Workflow source IDs: `tidymodels_docs`, `r_conformal_inference_docs`, `r_xgboost_docs`.
Caveats:
- Keep the regularized baseline for communication when interpretability matters.

## 9. Alternatives Considered

- `RidgeCV / ElasticNetCV`: interpretable_baseline - Use `lasso` as the reportable regularized baseline when communication or conservative claims matter. Sources: `sklearn_ridgecv_docs`, `sklearn_elasticnetcv_docs`, `r_glmnet_docs`.
- `HistGradientBoostingRegressor`: secondary_candidate - Useful nonlinear tabular baseline when validation beats regularized linear models. Sources: `sklearn_hist_gradient_boosting_docs`, `gbdt_vs_dl_tabular`.
- `RandomForestRegressor`: secondary_candidate - Retain as a benchmark, but block unqualified use if overfitting diagnostics are poor. Sources: `sklearn_random_forest_regressor_docs`, `sklearn_ensemble_user_guide`.
- `OLS coefficient interpretation`: blocked_for_inference - OLS can be a prediction baseline, but coefficient interpretation requires diagnostic support. Sources: `statsmodels_ols_docs`, `statsmodels_regression_diagnostics`.

## 10. Evidence And Provenance

Evidence status: `mixed`.
Recommendation source IDs: `sklearn_linear_model_user_guide`, `sklearn_ridge_docs`, `sklearn_ridgecv_docs`, `sklearn_elasticnetcv_docs`, `r_glmnet_docs`, `sklearn_pipeline_docs`, `sklearn_cross_validation_docs`, `sklearn_model_selection`, `sklearn_ensemble_user_guide`, `sklearn_hist_gradient_boosting_docs`, `sklearn_random_forest_regressor_docs`, `gbdt_vs_dl_tabular`, `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs`, `awesome_conformal`, `ale_apley_zhu`, `lei_distribution_free_regression`, `autogluon_tabular`, `sklearn_linear_regression_api_docs`, `data_analysis_regression_multilevel`, `tidymodels_docs`.
Decision source IDs: `sklearn_linear_model_user_guide`, `sklearn_ridge_docs`, `sklearn_ridgecv_docs`, `sklearn_elasticnetcv_docs`, `r_glmnet_docs`, `sklearn_pipeline_docs`, `sklearn_cross_validation_docs`, `sklearn_model_selection`, `sklearn_ensemble_user_guide`, `sklearn_hist_gradient_boosting_docs`, `sklearn_random_forest_regressor_docs`, `gbdt_vs_dl_tabular`, `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs`, `awesome_conformal`, `ale_apley_zhu`, `lei_distribution_free_regression`, `autogluon_tabular`, `sklearn_linear_regression_api_docs`, `data_analysis_regression_multilevel`, `tidymodels_docs`.
Retrieved source IDs: `ale_apley_zhu`, `angelopoulos_bates_conformal`, `applied_predictive_modeling`, `autogluon_tabular`, `awesome_conformal`, `breusch_pagan_test`, `brier_score`, `calibration_van_calster`, `companion_applied_regression`, `cook_distance`, `cox_life_tables`, `cqr`, `data_analysis_regression_multilevel`, `dvc_docs`, `elastic_net_zou_hastie`, `esl`, `gam_hastie_tibshirani`, `gbdt_vs_dl_tabular`, `gpml`, `hidden_technical_debt`, `islr`, `kaplan_meier`, `leakage_kaufman`, `leakage_reproducibility_kapoor`, `lei_distribution_free_regression`, `lifelines_docs`, `lightgbm_docs`, `long_ervin_hc_se`, `mapie_docs`, `mlflow_docs`, `nested_cv_varma_simon`, `precision_recall_davis_goadrich`, `pygam_docs`, `r_glmnet_docs`, `r_survival_docs`, `random_forests_breiman`, `reproducible_research_peng`, `ridge_hoerl_kennard`, `roc_fawcett`, `scikit_survival_docs`, `shafer_vovk_conformal_tutorial`, `sklearn_calibration_docs`, `sklearn_docs`, `sklearn_linear_model_user_guide`, `sklearn_linear_regression_api_docs`, `sklearn_model_selection`, `sklearn_ridge_docs`, `statsmodels_gam`, `statsmodels_influence`, `statsmodels_regression_diagnostics`, `therneau_grambsch`, `vif_belsley`, `white_hc_covariance`, `wood_gam`, `feature_engineering_selection`, `sklearn_inspection_docs`, `sklearn_inspection_examples`, `sklearn_blog_examples`, `sklearn_regression_metrics_docs`, `sklearn_docs_repo`, `r_rms_docs`, `statsmodels_statespace_docs`.
Retrieval backend: requested `chroma`, used `chroma`, fallback `False`.

## 11. Validator Gate

Approved: `True`.
RAG support check: `passed`.
- Blocked recommendation: ols_baseline_coefficient_interpretation Reason: Severe multicollinearity makes individual OLS coefficient interpretation unstable.
- Blocked recommendation: classical_ols_inference Reason: Heteroscedasticity invalidates classical OLS standard errors.
- Blocked recommendation: unqualified_ols_summary Reason: Influential observations are present.
- Blocked recommendation: random_forest Reason: Model is too flexible for an unqualified MVP recommendation.
- Warning: Prediction metrics can still be compared, but classical OLS inference is not defensible.
- Warning: Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only.

## 12. Limitations And Forbidden Claims

- Regularized linear models stabilize prediction under correlated predictors, but coefficients are not causal effects.
- Tree and GBDT candidates should be retained only when validation shows a material gain over simpler baselines.
- Heteroscedasticity affects classical inference; prediction metrics remain usable, but standard errors require robust covariance.
- Ordinary split conformal prediction supports marginal coverage under exchangeability, not unrestricted conditional coverage.
- Do not interpret predictive performance as causal evidence.
- Do not use test data for preprocessing, tuning, or model selection.
- Do not interpret individual OLS coefficients as stable under severe multicollinearity.
- Do not make classical OLS p-value claims without robust covariance.
- Do not claim conditional coverage from ordinary split conformal prediction.

## 13. Clarification State

No clarification questions are blocking this recommendation.
