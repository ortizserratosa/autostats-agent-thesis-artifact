Use **HistGradientBoostingRegressor** to predict total_rentals — it is the empirical winner and the advisor-confirmed recommendation for this dataset.

The deterministic executor ranked all five candidates on held-out RMSE, R², conformal interval width, and empirical coverage. HistGradientBoosting came out on top with a test RMSE of 639 and R² of 0.898, compared to Ridge at RMSE 836 and R² of 0.826 — roughly a 23.5% RMSE improvement over the regularized linear baseline. Both the executor-selected model and the advisor-recommended model are the same: `hist_gradient_boosting`. Ridge is retained as the interpretable baseline for communication purposes, not as the performance leader.

---

## How your intent shaped the recommendation

You asked for a comparison of linear and nonlinear models with 90% prediction intervals. That interval-aware framing meant the executor also evaluated conformal interval width alongside RMSE. HistGradientBoosting produced the narrowest average interval (≈1,894 units) while achieving empirical coverage of 89.1% against a 90% target — a better balance than any linear candidate. Ridge's interval was ≈2,379 units wide at the same empirical coverage, and RandomForest's interval was ≈2,133 units but came with a severe generalization gap (61%) that blocks it from an unqualified recommendation.

---

## Trade-offs

- **HistGradientBoosting** wins on RMSE, R², and interval width, but it is not as directly interpretable as a linear model. Its generalization gap (≈34%) is moderate and acceptable given the cross-validated RMSE of 696.
- **Ridge** is the right choice when you need to communicate a simpler, more stable model. Its coefficients are still not reliable for cause-and-effect claims — this is a prediction task, not a cause-and-effect analysis — and severe multicollinearity (max VIF ≈ 1,316 between `temperature_normalized` and `feeling_temperature_normalized`) makes individual coefficient interpretation unstable regardless of regularization.
- **RandomForest** is blocked from an unqualified recommendation due to its 61% generalization gap; it would need further complexity tuning before use.
- **OLS and Lasso** are usable as prediction baselines only. Classical OLS standard errors are invalid here (Breusch-Pagan p ≈ 1.2×10⁻⁹ confirms heteroscedasticity), and 32 observations exceed the Cook's-distance influence threshold. If you need OLS inference at all, use HC3 robust covariance.

---

## Software workflow

**Python (primary path):**

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score, train_test_split
from mapie.regression import MapieRegressor

# Keep preprocessing inside a split-aware Pipeline
pipe_hgb = Pipeline([
    ("scaler", StandardScaler()),
    ("model", HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=240, max_depth=3, min_samples_leaf=10))
])

# Compare against Ridge baseline
pipe_ridge = Pipeline([("scaler", StandardScaler()), ("model", RidgeCV())])

# Calibrate split-conformal intervals on a held-out calibration split
# (disjoint from training — never tune or calibrate on the final test set)
mapie = MapieRegressor(estimator=pipe_hgb, method="base", cv="prefit")
mapie.fit(X_calib, y_calib)
y_pred, y_pi = mapie.predict(X_test, alpha=0.10)  # 90% target coverage
```

Report RMSE, R², empirical coverage, and average interval width for both models.

**R (alternative / reproducibility path):**

Use `tidymodels` with `rsample`-style resampling to keep preprocessing inside validation folds. Compare a `boost_tree` (via `xgboost`) engine against a `glmnet` ridge or elastic-net baseline. Report held-out metrics and split-conformal interval behavior using `conformalInference`. Keep the regularized baseline for any communication where interpretability matters.

---

## Prediction intervals

The 90% prediction intervals here are **split-conformal marginal intervals**, not classical parametric intervals. They are calibrated on a separate 146-observation calibration split (disjoint from training and test). The conformal quantile (`q_hat`) for HistGradientBoosting was ≈947 units, producing symmetric intervals of average width ≈1,894 units. Empirical coverage on the test set was 89.1%, close to the 90% target. These intervals carry a marginal coverage guarantee under exchangeability — they do not guarantee conditional coverage for every subgroup or time period

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.