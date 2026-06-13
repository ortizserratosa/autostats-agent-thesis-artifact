# Conformal Prediction Demo

Split conformal prediction is used to wrap a Ridge regression baseline with finite-sample marginal prediction intervals.

## Design

- Train size: 600
- Calibration size: 200
- Test size: 200
- Target coverage: 0.900
- Empirical coverage: 0.905
- Average interval width: 5.691
- Conformal residual quantile: 2.846

## Validator-Relevant Statements

- Calibration data are held out from model fitting.
- Empirical coverage is reported on untouched test data.
- The exchangeability assumption is stated explicitly.
- The interval claim is marginal coverage only; no subgroup-specific guarantee is asserted.

## Evidence

Retrieved source IDs: angelopoulos_bates_conformal, applied_predictive_modeling, breusch_pagan_test, brier_score, calibration_van_calster, companion_applied_regression, conformal_reliable_ml, cook_distance, cqr, distribution_free_inference, dvc_docs, elastic_net_zou_hastie, esl, gam_hastie_tibshirani, gbdt_vs_dl_tabular, gpml, hidden_technical_debt, islr, leakage_kaufman, leakage_reproducibility_kapoor, lei_distribution_free_regression, lightgbm_docs, long_ervin_hc_se, mapie_docs, mapie_regression_docs, mlflow_docs, nested_cv_varma_simon, precision_recall_davis_goadrich, pygam_docs, r_conformal_inference_docs, r_glmnet_docs, random_forests_breiman, reproducible_research_peng, ridge_hoerl_kennard, roc_fawcett, shafer_vovk_conformal_tutorial, sklearn_calibration_docs, sklearn_docs, sklearn_model_selection, sklearn_ridge_docs, statsmodels_gam, statsmodels_influence, statsmodels_regression_diagnostics, vif_belsley, white_hc_covariance, wood_gam
