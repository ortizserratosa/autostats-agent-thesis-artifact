# Model Recommendation Report

## 1. Objective Interpretation

Interpreted objectives: `prediction`, `interpretable_ml`, `conformal_prediction`, `tabular_ml`. Problem type: `regression`. Workflow ready: `True`.

## 2. Primary Recommendation

Primary family: `regularized_linear_models`. Methods: `RidgeCV`, `ElasticNetCV`. Strength: `high`. Validator status: `approved`.

## 3. Why This Is Recommended

- Use a split-aware scikit-learn or tidymodels pipeline before comparing model families.
- RidgeCV and ElasticNetCV are conservative MVP defaults for tabular regression because penalty selection is cross-validated.
- Severe multicollinearity was detected (max VIF=1316.35), so unqualified OLS coefficient interpretation is blocked.
- Wrap the selected predictor with split conformal intervals when calibrated predictive uncertainty is requested.
- The runtime leaderboard favored a gradient boosting candidate, so keep it as a challenger while preserving the regularized baseline.

## 4. Required Diagnostics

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

## 5. Python Workflow

Packages: `scikit-learn`, `MAPIE`.
- Build a ColumnTransformer for numeric/categorical preprocessing.
- Fit RidgeCV and ElasticNetCV inside a Pipeline with cross-validation.
- Compare against HistGradientBoostingRegressor and RandomForestRegressor on an untouched test split.
- If intervals are requested, calibrate split conformal residual intervals on data disjoint from training.
Workflow source IDs: `sklearn_pipeline_docs`, `sklearn_ridgecv_docs`, `sklearn_elasticnetcv_docs`, `sklearn_model_selection`, `mapie_regression_docs`.
Caveats:
- Keep preprocessing inside the cross-validation pipeline.
- Do not tune or calibrate on the final test set.

## 6. R Workflow

Packages: `glmnet`, `tidymodels`, `yardstick`, `rsample`, `conformalInference`.
- Create split-aware resamples with rsample.
- Use glmnet or tidymodels workflows for ridge/elastic net tuning.
- Report RMSE/R2 and interval coverage where applicable.
Workflow source IDs: `r_glmnet_docs`, `tidymodels_docs`, `r_conformal_inference_docs`.
Caveats:
- Use robust inference tooling only for inference claims, not as a substitute for predictive validation.

## 7. Alternatives Considered

- `HistGradientBoostingRegressor`: secondary_candidate - Useful nonlinear tabular baseline when validation beats regularized linear models. Sources: `sklearn_hist_gradient_boosting_docs`, `gbdt_vs_dl_tabular`.
- `RandomForestRegressor`: secondary_candidate - Retain as a benchmark, but block unqualified use if overfitting diagnostics are poor. Sources: `sklearn_random_forest_regressor_docs`, `sklearn_ensemble_user_guide`.
- `OLS coefficient interpretation`: blocked_for_inference - OLS can be a prediction baseline, but coefficient interpretation requires diagnostic support. Sources: `statsmodels_ols_docs`, `statsmodels_regression_diagnostics`.

## 8. Evidence And Provenance

Evidence status: `mixed`.
Recommendation source IDs: `sklearn_linear_model_user_guide`, `sklearn_ridge_docs`, `sklearn_ridgecv_docs`, `sklearn_elasticnetcv_docs`, `r_glmnet_docs`, `sklearn_pipeline_docs`, `sklearn_cross_validation_docs`, `sklearn_model_selection`, `sklearn_ensemble_user_guide`, `sklearn_hist_gradient_boosting_docs`, `sklearn_random_forest_regressor_docs`, `gbdt_vs_dl_tabular`, `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs`, `awesome_conformal`, `vime`, `sklearn_lassocv_docs`, `sklearn_linear_regression_api_docs`, `statsmodels_mixedlm_docs`.
Retrieved source IDs: `angelopoulos_bates_conformal`, `applied_predictive_modeling`, `awesome_conformal`, `breusch_pagan_test`, `brier_score`, `calibration_van_calster`, `companion_applied_regression`, `cook_distance`, `cox_life_tables`, `cqr`, `dvc_docs`, `elastic_net_zou_hastie`, `esl`, `gam_hastie_tibshirani`, `gbdt_vs_dl_tabular`, `gpml`, `hidden_technical_debt`, `islr`, `kaplan_meier`, `leakage_kaufman`, `leakage_reproducibility_kapoor`, `lifelines_docs`, `lightgbm_docs`, `long_ervin_hc_se`, `mapie_docs`, `mlflow_docs`, `nested_cv_varma_simon`, `precision_recall_davis_goadrich`, `pygam_docs`, `r_glmnet_docs`, `r_survival_docs`, `random_forests_breiman`, `reproducible_research_peng`, `ridge_hoerl_kennard`, `roc_fawcett`, `scikit_survival_docs`, `shafer_vovk_conformal_tutorial`, `sklearn_calibration_docs`, `sklearn_docs`, `sklearn_elasticnetcv_docs`, `sklearn_lassocv_docs`, `sklearn_linear_regression_api_docs`, `sklearn_model_selection`, `sklearn_ridge_docs`, `statsmodels_gam`, `statsmodels_influence`, `statsmodels_mixedlm_docs`, `statsmodels_regression_diagnostics`, `therneau_grambsch`, `vif_belsley`, `vime`, `white_hc_covariance`, `wood_gam`, `autogluon_tabular`, `sklearn_ensemble_user_guide`, `tabtransformer`, `tabpfn`, `revisiting_dl_tabular`, `tabnet`, `deepgbm`, `sklearn_inspection_docs`, `saint`.
Retrieval backend: requested `chroma`, used `chroma`, fallback `False`.

## 9. Validator Gate

Approved: `True`.
RAG support check: `passed`.
- Blocked recommendation: ols_baseline_coefficient_interpretation Reason: Severe multicollinearity makes individual OLS coefficient interpretation unstable.
- Blocked recommendation: classical_ols_inference Reason: Heteroscedasticity invalidates classical OLS standard errors.
- Blocked recommendation: unqualified_ols_summary Reason: Influential observations are present.
- Blocked recommendation: random_forest Reason: Model is too flexible for an unqualified MVP recommendation.
- Warning: Prediction metrics can still be compared, but classical OLS inference is not defensible.
- Warning: Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only.

## 10. Limitations And Forbidden Claims

- Regularized linear models stabilize prediction under correlated predictors, but coefficients are not causal effects.
- Tree and GBDT candidates should be retained only when validation shows a material gain over simpler baselines.
- Heteroscedasticity affects classical inference; prediction metrics remain usable, but standard errors require robust covariance.
- Ordinary split conformal prediction supports marginal coverage under exchangeability, not unrestricted conditional coverage.
- Do not interpret predictive performance as causal evidence.
- Do not use test data for preprocessing, tuning, or model selection.
- Do not interpret individual OLS coefficients as stable under severe multicollinearity.
- Do not make classical OLS p-value claims without robust covariance.
- Do not claim conditional coverage from ordinary split conformal prediction.

## 11. Clarification State

No clarification questions are blocking this recommendation.
