Start with regularized linear models (RidgeCV or ElasticNetCV) as your safe baseline, then promote HistGradientBoostingRegressor as the primary predictor if validation confirms a material gain — which the runtime leaderboard did show here. This is a **prediction task**, not a cause-and-effect analysis, so the goal is minimizing held-out error rather than interpreting coefficients.

## Why HistGradientBoosting is the leading candidate

The runtime leaderboard showed a clear gap: gradient boosting substantially cut RMSE compared to ridge or lasso on held-out data, with a modest generalization gap (train vs. test R²) that is acceptable. RandomForest was flagged as a secondary candidate only — its generalization gap indicated overfitting without further tuning, so it should not be used as a primary model without explicit complexity tuning and validation confirmation.

OLS coefficient interpretation is blocked for this dataset: diagnostics found severe multicollinearity (max VIF = 637 for longitude/latitude), strong heteroscedasticity, and a large number of high-influence observations. These conditions make classical OLS standard errors and individual coefficient claims unreliable. If you run OLS for any reason, use HC3 robust standard errors and avoid classical p-value claims.

---

## Python workflow

Using **scikit-learn** and **MAPIE**:

1. Build a `ColumnTransformer` for numeric/categorical preprocessing — keep all preprocessing **inside** the cross-validation pipeline so no test-fold information leaks into fitting.
2. Fit `HistGradientBoostingRegressor` inside a `Pipeline`; tune `learning_rate`, `max_depth`, and `min_samples_leaf` via cross-validation on training data only.
3. Keep `RidgeCV` and `ElasticNetCV` as live baselines inside the same pipeline structure.
4. Compare all candidates on an **untouched** held-out test split.
5. If prediction intervals are needed, calibrate split conformal residual intervals using MAPIE on a calibration split that is **disjoint from both training and test data**. Do not tune or calibrate on the final test set.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from mapie.regression import MapieRegressor

# Split first — never let test data touch preprocessing or tuning
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Regularized linear baseline
ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", RidgeCV())])
ridge_pipe.fit(X_train, y_train)

# GBDT challenger
gbdt_pipe = Pipeline([("model", HistGradientBoostingRegressor(random_state=42))])
gbdt_pipe.fit(X_train, y_train)

# Conformal intervals — calibrate on a held-out calibration split, not the test set
X_tr, X_cal, y_tr, y_cal = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
mapie = MapieRegressor(gbdt_pipe, method="base", cv="prefit")
mapie.fit(X_cal, y_cal)
y_pred, y_pi = mapie.predict(X_test, alpha=0.10)
```

---

## R workflow

Using **glmnet**, **tidymodels**, and **conformalInference**:

1. Create split-aware resamples with `rsample` — keep preprocessing inside the workflow so folds stay clean.
2. Tune ridge and elastic net penalties via `glmnet` or `tidymodels` workflows; report RMSE and R² with `yardstick`.
3. For the gradient boosting path, use a tidymodels-compatible GBDT engine (e.g., `xgboost` or `lightgbm` via `parsnip`) with the same resampling discipline.
4. Calibrate conformal intervals with `conformalInference` on a **separate calibration split**, not the test fold.
5. Use robust inference tooling only for inference claims — it is not a substitute for predictive validation.

---

## Prediction intervals

Split conformal prediction provides **marginal coverage** under an exchangeability assumption. It does not guarantee coverage for every subgroup or region of the feature space — that would require stronger methods such as conformalized quantile regression. Report empirical coverage and average interval width on the held-out test set, and include an exchangeability statement when documenting results.

---

## Diagnostics and caveats

| Issue | Finding | Action |
|---|---|---|
| Multicollinearity | Max VIF = 637 (longitude/latitude); average_rooms and average_bedrooms also highly col

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.