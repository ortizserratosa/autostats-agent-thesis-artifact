# AutoStats-Agent User Workflow Summary

## 1. Methodological Recommendation

Selected model family: `hist_gradient_boosting`. hist_gradient_boosting achieved the strongest held-out ranking after comparing RMSE, conformal calibration, interval width, and latency. Important diagnostics: max VIF 8.15, condition number 8.26, Breusch-Pagan p-value 0.04156. Performance summary: test RMSE 264.678, test R2 0.810, latency 0.228s. Uncertainty summary: target coverage 0.900, empirical coverage 0.953, average interval width 917.322. Validator status: `approved`.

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


## 2. Binary Software Mapping: Python vs R

| Role | Python | R | Provenance | Source IDs |
|---|---|---|---|---|
| Selected Model | `sklearn.ensemble.HistGradientBoostingRegressor` | `xgboost::xgboost` | `full_text`=2, `summary_note`=1 | `sklearn_hist_gradient_boosting_docs`, `xgboost_docs`, `gbdt_vs_dl_tabular` |
| Uncertainty Method | `mapie.regression.MapieRegressor` | `conformalInference::conformal.pred` | `full_text`=2, `summary_note`=2 | `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs` |
| Inference Guardrail | `statsmodels.api.OLS.fit(cov_type="HC3")` | `sandwich::vcovHC(type = "HC3") + lmtest::coeftest` | `full_text`=3, `metadata_only`=1 | `statsmodels_regression_diagnostics`, `statsmodels_robust_covariance_docs`, `white_hc_covariance`, `r_sandwich_docs` |

## 3. Limitations & Forbidden Claims

- Do not interpret coefficients causally unless identification assumptions and research design justify it.
- Do not claim external validity beyond the observed dataset.
- Do not treat predictive performance as causal evidence.
- Do not overinterpret high-cardinality categorical features without validation.
- If heteroscedasticity is present, do not rely on non-robust standard errors.
- Validator warning: Prediction metrics can still be compared, but classical OLS inference is not defensible.
- Validator warning: Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only.
- Blocked claim: Heteroscedasticity invalidates classical OLS standard errors. 
- Blocked claim: Influential observations are present. 
- Blocked claim: Model is too flexible for an unqualified MVP recommendation. 
- Inference Guardrail: At least one cited source is metadata-only in the local corpus and should be treated as scope support rather than passage-level evidence.
