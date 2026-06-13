# AutoStats-Agent User Workflow Summary

## 1. Methodological Recommendation

Selected model family: `hist_gradient_boosting`. hist_gradient_boosting achieved the strongest held-out ranking after comparing RMSE, conformal calibration, interval width, and latency. Important diagnostics: max VIF 1316.35, condition number 29.63, Breusch-Pagan p-value 1.242e-09. Performance summary: test RMSE 638.826, test R2 0.898, latency 0.377s. Uncertainty summary: target coverage 0.900, empirical coverage 0.891, average interval width 1893.964. Validator status: `approved`.

### Evidence Cards

#### Selected Model
Histogram gradient boosting is the selected nonlinear baseline for this run. hist_gradient_boosting achieved the strongest held-out ranking after comparing RMSE, conformal calibration, interval width, and latency.
Provenance summary: `full_text`=2, `summary_note`=1; provenance types: `official_full_text`=2, `open_access_derived_excerpt`=1.
Source IDs: `sklearn_hist_gradient_boosting_docs`, `xgboost_docs`, `gbdt_vs_dl_tabular`
Evidence snippets: Histogram gradient boosting reference for the planned tabular benchmark. | Official reference for gradient boosted trees and model parameters.

#### Uncertainty Method
Prediction intervals are grounded in split conformal calibration and should be reported as marginal coverage under exchangeability, not conditional guarantees.
Provenance summary: `full_text`=2, `summary_note`=2; provenance types: `official_doc_derived_excerpt`=1, `official_full_text`=2, `open_access_derived_excerpt`=1.
Source IDs: `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs`
Evidence snippets: Official MAPIE documentation for prediction intervals and sets. | updates for versions 1.5.0 and above. View page source ## MAPIE - Model Agnostic Prediction Interval Estimator  🎉 MAPIE v1 is live! 🎉 You’re seeing the documentation of this new version, which introduces major change...

#### Inference Guardrail
Detected heteroscedasticity means coefficient inference should use HC3 or sandwich-style robust covariance rather than classical OLS standard errors.
Provenance summary: `full_text`=3, `metadata_only`=1; provenance types: `official_full_text`=3, `policy_blocked`=1.
Source IDs: `statsmodels_regression_diagnostics`, `statsmodels_robust_covariance_docs`, `white_hc_covariance`, `r_sandwich_docs`
Evidence snippets: Official examples for regression diagnostic tests. | Robust covariance support for heteroscedasticity-safe inference.

#### Interpretation Guardrail
Severe multicollinearity means coefficient-level interpretation should be treated cautiously even if a linear model wins on held-out prediction.
Provenance summary: `full_text`=2, `metadata_only`=2; provenance types: `official_full_text`=2, `policy_blocked`=2.
Source IDs: `sklearn_ridge_docs`, `r_glmnet_docs`, `ridge_hoerl_kennard`, `elastic_net_zou_hastie`
Evidence snippets: Prediction Latency Prediction Latency Compressive sensing: tomography reconstruction with L1 prior (Lasso) Compressive sensing: tomography reconstruction with L1 prior (Lasso) Comparison of kernel ridge and Gaussian p... | R implementation reference for elastic net regularization.


## 2. Binary Software Mapping: Python vs R

| Role | Python | R | Provenance | Source IDs |
|---|---|---|---|---|
| Selected Model | `sklearn.ensemble.HistGradientBoostingRegressor` | `xgboost::xgboost` | `full_text`=2, `summary_note`=1 | `sklearn_hist_gradient_boosting_docs`, `xgboost_docs`, `gbdt_vs_dl_tabular` |
| Uncertainty Method | `mapie.regression.MapieRegressor` | `conformalInference::conformal.pred` | `full_text`=2, `summary_note`=2 | `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs` |
| Inference Guardrail | `statsmodels.api.OLS.fit(cov_type="HC3")` | `sandwich::vcovHC(type = "HC3") + lmtest::coeftest` | `full_text`=3, `metadata_only`=1 | `statsmodels_regression_diagnostics`, `statsmodels_robust_covariance_docs`, `white_hc_covariance`, `r_sandwich_docs` |
| Interpretation Guardrail | `sklearn.linear_model.RidgeCV` | `glmnet::cv.glmnet` | `full_text`=2, `metadata_only`=2 | `sklearn_ridge_docs`, `r_glmnet_docs`, `ridge_hoerl_kennard`, `elastic_net_zou_hastie` |

## 3. Limitations & Forbidden Claims

- Do not interpret coefficients causally unless identification assumptions and research design justify it.
- Do not claim external validity beyond the observed dataset.
- Do not treat predictive performance as causal evidence.
- Do not overinterpret high-cardinality categorical features without validation.
- If heteroscedasticity is present, do not rely on non-robust standard errors.
- Do not interpret individual OLS coefficients as stable when multicollinearity is severe.
- Validator warning: Prediction metrics can still be compared, but classical OLS inference is not defensible.
- Validator warning: Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only.
- Blocked claim: Severe multicollinearity makes individual OLS coefficient interpretation unstable. 
- Blocked claim: Heteroscedasticity invalidates classical OLS standard errors. 
- Blocked claim: Influential observations are present. 
- Blocked claim: Model is too flexible for an unqualified MVP recommendation. 
- Inference Guardrail: At least one cited source is metadata-only in the local corpus and should be treated as scope support rather than passage-level evidence.
- Interpretation Guardrail: At least one cited source is metadata-only in the local corpus and should be treated as scope support rather than passage-level evidence.
