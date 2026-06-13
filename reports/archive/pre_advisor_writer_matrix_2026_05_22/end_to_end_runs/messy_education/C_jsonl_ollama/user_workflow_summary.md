# AutoStats-Agent User Workflow Summary

## 1. Methodological Recommendation

Selected model family: `ridge`. Severe multicollinearity favors Ridge; its held-out error is within 5 percent of the best candidate while offering a more stable linear baseline. Important diagnostics: max VIF 30.77, condition number 99.62, Breusch-Pagan p-value 0.1747. Performance summary: test RMSE 5.848, test R2 0.675, latency 0.029s. Uncertainty summary: target coverage 0.900, empirical coverage 0.958, average interval width 21.818. Validator status: `approved`.

### Evidence Cards

#### Selected Model
Ridge-style regularization is the selected predictive model for this run. Severe multicollinearity favors Ridge; its held-out error is within 5 percent of the best candidate while offering a more stable linear baseline.
Provenance summary: `full_text`=3, `metadata_only`=1; provenance types: `official_full_text`=3, `policy_blocked`=1.
Source IDs: `sklearn_ridge_docs`, `sklearn_ridgecv_docs`, `r_glmnet_docs`, `ridge_hoerl_kennard`
Evidence snippets: Implementation evidence for Ridge regression and scikit-learn workflows under multicollinearity. | Ridge penalty selection by cross-validation.

#### Uncertainty Method
Prediction intervals are grounded in split conformal calibration and should be reported as marginal coverage under exchangeability, not conditional guarantees.
Provenance summary: `full_text`=2, `summary_note`=2; provenance types: `official_doc_derived_excerpt`=1, `official_full_text`=2, `open_access_derived_excerpt`=1.
Source IDs: `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs`
Evidence snippets: Official MAPIE documentation for prediction intervals and sets. | updates for versions 1.5.0 and above. View page source ## MAPIE - Model Agnostic Prediction Interval Estimator  🎉 MAPIE v1 is live! 🎉 You’re seeing the documentation of this new version, which introduces major change...

#### Interpretation Guardrail
Severe multicollinearity means coefficient-level interpretation should be treated cautiously even if a linear model wins on held-out prediction.
Provenance summary: `full_text`=2, `metadata_only`=2; provenance types: `official_full_text`=2, `policy_blocked`=2.
Source IDs: `sklearn_ridge_docs`, `r_glmnet_docs`, `ridge_hoerl_kennard`, `elastic_net_zou_hastie`
Evidence snippets: Implementation evidence for Ridge regression and scikit-learn workflows under multicollinearity. | R implementation reference for elastic net regularization.


## 2. Binary Software Mapping: Python vs R

| Role | Python | R | Provenance | Source IDs |
|---|---|---|---|---|
| Selected Model | `sklearn.linear_model.RidgeCV` | `glmnet::cv.glmnet(alpha = 0)` | `full_text`=3, `metadata_only`=1 | `sklearn_ridge_docs`, `sklearn_ridgecv_docs`, `r_glmnet_docs`, `ridge_hoerl_kennard` |
| Uncertainty Method | `mapie.regression.MapieRegressor` | `conformalInference::conformal.pred` | `full_text`=2, `summary_note`=2 | `mapie_docs`, `mapie_regression_docs`, `angelopoulos_bates_conformal`, `r_conformal_inference_docs` |
| Interpretation Guardrail | `sklearn.linear_model.RidgeCV` | `glmnet::cv.glmnet` | `full_text`=2, `metadata_only`=2 | `sklearn_ridge_docs`, `r_glmnet_docs`, `ridge_hoerl_kennard`, `elastic_net_zou_hastie` |

## 3. Limitations & Forbidden Claims

- Do not interpret coefficients causally unless identification assumptions and research design justify it.
- Do not claim external validity beyond the observed dataset.
- Do not treat predictive performance as causal evidence.
- Do not overinterpret high-cardinality categorical features without validation.
- Do not interpret individual OLS coefficients as stable when multicollinearity is severe.
- Validator warning: High-cardinality categorical predictors were detected; keep preprocessing split-aware and review whether grouped, target-derived, or rare-level encodings are needed.
- Validator warning: Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only.
- Blocked claim: Severe multicollinearity makes individual OLS coefficient interpretation unstable. 
- Blocked claim: Influential observations are present. 
- Selected Model: At least one cited source is metadata-only in the local corpus and should be treated as scope support rather than passage-level evidence.
- Interpretation Guardrail: At least one cited source is metadata-only in the local corpus and should be treated as scope support rather than passage-level evidence.
