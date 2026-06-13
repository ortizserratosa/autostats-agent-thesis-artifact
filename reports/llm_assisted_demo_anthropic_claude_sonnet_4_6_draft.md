# Methodological Report: Model Selection for Regression Analysis

---

## 1. Research Objective

This report documents the model selection process for a supervised regression task involving 374 training observations and 146 test observations across five candidate features: `x1_signal`, `x2_collinear`, `x3_nonlinear`, `x4_irrelevant`, and `x5_binary`. The objective is to identify a defensible predictive model given the observed data characteristics, while transparently reporting diagnostic findings that constrain the set of admissible modelling choices.

---

## 2. Diagnostics

### 2.1 Multicollinearity

Variance Inflation Factor (VIF) analysis revealed extreme multicollinearity between `x1_signal` and `x2_collinear` (VIF ≈ 359.77 and 359.73, respectively; pairwise Pearson |r| = 0.9986). The remaining features (`x3_nonlinear`, `x4_irrelevant`, `x5_binary`) exhibited VIFs near 1.0, indicating no collinearity concern. The design matrix condition number of 42.13 further confirms near-singularity in the predictor space. Per Belsley et al. (*vif_belsley*), VIF values of this magnitude render individual OLS coefficient estimates numerically unstable and uninterpretable.

### 2.2 Heteroscedasticity

The Breusch–Pagan test (*breusch_pagan_test*) returned a test statistic of 11.65 with p = 0.040, providing statistically significant evidence of heteroscedasticity at the 5% level. This invalidates classical OLS standard errors and associated p-values for inference purposes.

### 2.3 Influential Observations

Cook's distance screening identified **13 observations** exceeding the flagging threshold (max Cook's D = 0.097 vs. threshold = 0.011). Leverage analysis identified **17 high-leverage observations** (max leverage = 0.097 vs. threshold = 0.032). These findings, consistent with guidance in *statsmodels_influence* and *cook_distance*, indicate that OLS estimates may be disproportionately driven by a subset of the data.

### 2.4 Model Fit

The OLS baseline achieved R² = 0.146 (adjusted R² = 0.135), indicating that the current feature set explains only a modest proportion of outcome variance. The largest classical p-value among predictors was 0.811 (HC3-robust: 0.797), suggesting that several features do not contribute meaningfully to prediction under either inference framework.

### 2.5 Data Leakage

A feature named `leakage_proxy` was detected as a target-derived or suspiciously target-correlated variable (*leakage_kaufman*, *leakage_reproducibility_kapoor*). This feature was excluded from all modelling pipelines prior to analysis.

---

## 3. Evidence Retrieved

The following sources informed the diagnostic and modelling decisions in this report:

- **Multicollinearity**: *vif_belsley*, *companion_applied_regression*, *islr*, *esl*
- **Ridge regression rationale**: *ridge_hoerl_kennard*, *sklearn_ridge_docs*, *r_glmnet_docs*, *elastic_net_zou_hastie*, *islr*, *esl*, *applied_predictive_modeling*
- **Heteroscedasticity and robust inference**: *breusch_pagan_test*, *r_lmtest_docs*, *long_ervin_hc_se*, *white_hc_covariance*, *r_sandwich_docs*, *statsmodels_regression_diagnostics*
- **Influence diagnostics**: *cook_distance*, *statsmodels_influence*, *statsmodels_regression_diagnostics*
- **Leakage prevention**: *leakage_kaufman*, *leakage_reproducibility_kapoor*
- **Model selection and resampling**: *nested_cv_varma_simon*, *sklearn_model_selection*, *reproducible_research_peng*
- **Reproducibility and pipeline integrity**: *mlflow_docs*, *dvc_docs*, *hidden_technical_debt*, *reproducible_research_peng*
- **Random forest over-fitting context**: *random_forests_breiman*, *islr*

---

## 4. Blocked Claims

The Validator blocked the following modelling approaches and inferential claims:

| Blocked Model / Claim | Reason | Evidence |
|---|---|---|
| **Leaky linear model** | Target-derived feature (`leakage_proxy`) present | *leakage_kaufman*, *leakage_reproducibility_kapoor* |
| **OLS coefficient interpretation** | Severe multicollinearity renders estimates unstable | max VIF = 359.77; condition number = 42.13 |
| **Classical OLS inference** (p-values, CIs) | Heteroscedasticity invalidates standard errors | Breusch–Pagan p = 0.040; *br