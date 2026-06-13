Start with regularized linear models (RidgeCV or ElasticNetCV) as your safe default for predicting California median house values, but treat HistGradientBoostingRegressor as a strong challenger — it materially outperformed the linear models on held-out data and is the runtime leaderboard winner.

## Why these models

The diagnostics reveal severe multicollinearity (max VIF = 637 for longitude/latitude), strong heteroscedasticity (Breusch-Pagan p ≈ 5.7e-187), and 555 high-influence observations. These conditions block unqualified OLS coefficient interpretation and classical standard errors entirely. Regularized linear models (Ridge, ElasticNet) stabilize prediction under correlated predictors by cross-validating the penalty, making them a conservative and interpretable starting point. That said, HistGradientBoosting achieved test R² = 0.83 and RMSE = 0.476 versus Ridge's R² = 0.58 and RMSE = 0.745 — a material gap that justifies keeping it as the primary challenger. RandomForest is blocked as an unqualified recommendation due to a 62% generalization gap, indicating overfitting without further tuning.

Remember: these are prediction models. Better predictive performance does not tell you anything about cause-and-effect relationships between features and house values.

## Software workflow

**R (main path):** Use `rsample` to create a held-out test split and calibration split before touching any data. Tune ridge and elastic net with `glmnet` or a `tidymodels` workflow, selecting alpha via cross-validation. Evaluate with `yardstick` (RMSE, R²). For conformal prediction intervals, use the `conformalInference` package on a calibration set that is completely disjoint from training. Report RMSE and empirical interval coverage.

**Python (comparison/reproducibility path):** Build a `ColumnTransformer` for numeric preprocessing, then fit `RidgeCV` and `ElasticNetCV` inside a `scikit-learn` `Pipeline` so preprocessing never leaks into cross-validation folds. Compare against `HistGradientBoostingRegressor` on the untouched test split. Wrap the chosen model with MAPIE's split conformal method for calibrated prediction intervals.

## Prediction intervals

Split conformal prediction was run on a 4,128-observation calibration set held out from training. At a 90% target coverage level, the empirical results were:

- **HistGradientBoosting:** 89.6% empirical coverage, average interval width ≈ 1.43 (in units of $100k)
- **Ridge:** 90.1% empirical coverage, average interval width ≈ 2.16

The gradient boosting intervals are substantially narrower while maintaining near-target coverage. Importantly, split conformal prediction provides marginal coverage under the exchangeability assumption — it does not guarantee that coverage holds uniformly across every subgroup or region of the feature space.

## Diagnostics and caveats

- **Do not interpret OLS or regularized linear model coefficients as stable effect estimates** given the extreme VIF values for latitude/longitude. These are prediction tools only.
- **Classical OLS standard errors are invalid** here; if you need inference, use HC3 robust covariance via `statsmodels` (Python) or `sandwich`/`lmtest` (R).
- **Influential observations:** 555 points exceed the Cook's distance screening threshold (max Cook's D = 0.82). Run a sensitivity analysis excluding these before drawing any strong conclusions.
- **RandomForest** should only be used after explicit complexity tuning (e.g., constraining `max_depth` or `min_samples_leaf`) and re-validation — its current generalization gap is too large for an unqualified recommendation.
- **Do not use the test set or calibration set for any preprocessing, tuning, or model selection decisions.**

## Evidence used

The workflow and model selection guidance draws on `sklearn_ridgecv_docs` and `sklearn_elasticnetcv_docs` for regularized linear model tuning, `r_glmnet_docs` for the R implementation path, `mapie_regression_docs` for conformal interval calibration, `sklearn_hist_gradient_boosting_docs` and `gbdt_vs_dl_tabular` for the gradient boosting challenger, and `r_conformal_inference_docs` for the R interval workflow.

## Practical next steps

1. Establish a clean three-way split: train / calibration / test — never reuse any split.
2. Fit RidgeCV and ElasticNetCV inside a pipeline as your regularized baseline; record selected alpha and cross-validated RMSE.
3. Fit HistGradientBoostingRegressor with the hyperparameters from the leaderboard (learning rate 0.05, max depth 5, 300 iterations, min samples leaf 15) and compare test RMSE directly against the linear baseline.
4. Calibrate split conformal intervals on the calibration set and report both empirical coverage and average interval width, noting that marginal coverage