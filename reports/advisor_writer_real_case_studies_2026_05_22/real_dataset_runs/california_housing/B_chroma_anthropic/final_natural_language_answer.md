**Use HistGradientBoostingRegressor as your primary model** for predicting `med_house_value_100k` — it is both the executor-selected empirical winner and the advisor-recommended model. On the held-out test set it achieved RMSE = 0.476 and R² = 0.827, compared to RMSE = 0.745 and R² = 0.577 for the best linear baseline (lasso), representing approximately a 36% RMSE improvement. The executor selected this model from the candidate set using held-out metrics alone; RAG evidence from `sklearn_hist_gradient_boosting_docs` and `gbdt_vs_dl_tabular` supports the methodological and software claims, not the metric ranking itself.

---

## Empirical Leaderboard

All five models were evaluated on the same 4,128-row test split with 90% target coverage for conformal intervals:

| Model | Test RMSE | Test R² | Interval Width | Empirical Coverage |
|---|---|---|---|---|
| **HistGradientBoosting** ✓ | **0.476** | **0.827** | **1.433** | 0.896 |
| RandomForest | 0.510 | 0.801 | 1.557 | 0.897 |
| Lasso | 0.745 | 0.577 | 2.157 | 0.900 |
| Ridge | 0.745 | 0.576 | 2.157 | 0.901 |
| OLS | 0.745 | 0.576 | 2.155 | 0.901 |

RandomForest was blocked from an unqualified recommendation because its generalization gap is 62.45% (train R² = 0.972 vs. test R² = 0.801), indicating overfitting that requires further tuning before it can be used reliably.

---

## Advisor Recommendation

Both the executor and advisor independently selected `hist_gradient_boosting`. The advisor also recommends keeping **lasso as the interpretable baseline** for communication purposes — its conformal intervals are wider (≈2.16 units vs. 1.43) but its behavior is more transparent and its generalization gap is negligible (2.8%). When stakeholders need to discuss individual predictor relationships, lasso is the appropriate reporting model, with the caveat that coefficients reflect prediction patterns and not cause-and-effect relationships.

---

## How Your Intent Shaped the Recommendation

Your request explicitly asked for diagnostics, model comparison, and 90% prediction intervals, which raised the uncertainty priority and triggered conformal interval calibration for all candidates. Because you requested both linear and nonlinear comparisons, lasso was retained as a named interpretable baseline rather than dropped. The interval-aware framing also means that interval width and empirical coverage are reported alongside RMSE and R² for every model.

---

## Trade-offs

HistGradientBoosting delivers materially better predictive accuracy and narrower prediction intervals than any linear model here, but it is less transparent — you cannot read off stable feature weights the way you might with a regularized linear model. The linear models (lasso, ridge, OLS) all perform similarly to each other, confirming that the nonlinear structure in this dataset is real and not just noise. RandomForest is a secondary candidate but requires complexity tuning before it is trustworthy. OLS coefficient interpretation is blocked by two hard diagnostic failures described below.

---

## Software Workflow

**Python (primary path)** using `scikit-learn` and `MAPIE`:

1. Build a `ColumnTransformer` for numeric preprocessing and keep it inside a split-aware `Pipeline` — never fit the scaler on test data (`sklearn_pipeline_docs`).
2. Fit `HistGradientBoostingRegressor` as the performance candidate alongside `RidgeCV` or `ElasticNetCV` as the interpretable baseline (`sklearn_ridgecv_docs`, `sklearn_elasticnetcv_docs`).
3. Evaluate both on the untouched test split; report RMSE, R², and cross-validated RMSE mean ± std.
4. Calibrate split-conformal prediction intervals using MAPIE on a calibration split disjoint from training (`mapie_regression_docs`). Report empirical coverage and average interval width.
5. Do not tune or calibrate on the final test set.

**R (comparison/reproducibility path)** using `tidymodels`, `conformalInference`, and `xgboost`:

1. Use `rsample`/`tidymodels`-style resampling to keep preprocessing inside validation folds (`tidymodels_docs`).
2. Compare the gradient boosting candidate against a `glmnet` ridge or elastic-net baseline (`r_glmnet_docs`).
3. Report held-out metrics and split-conformal interval behavior using `conformalInference` (`r_conformal_inference_docs`).
4. Keep the regularized baseline for communication when interpretability matters.

---

## Prediction Intervals

All intervals reported here are **split-