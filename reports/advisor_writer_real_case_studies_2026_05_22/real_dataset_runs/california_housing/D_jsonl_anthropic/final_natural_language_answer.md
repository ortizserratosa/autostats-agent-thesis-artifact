Use **HistGradientBoostingRegressor** to predict `med_house_value_100k` — it is the empirical winner and the validated recommendation for this dataset.

The deterministic executor ranked all five candidates by held-out RMSE on the same 4,128-observation test split. HistGradientBoosting achieved RMSE = 0.476 and R² = 0.827, compared to the best linear baseline (Lasso) at RMSE = 0.745 and R² = 0.577 — a 36.1% RMSE improvement. The executor selected it because that gain was material and the generalization gap (train RMSE 0.397 vs. test RMSE 0.476) remained reasonable. Both the executor and the advisor independently converged on `hist_gradient_boosting`; there is no disagreement between them. The interpretable baseline to keep for communication is **Lasso**, not OLS (see diagnostics below for why OLS inference is blocked).

## Empirical Leaderboard

| Model | Test RMSE | Test R² | Avg Interval Width | Empirical Coverage |
|---|---|---|---|---|
| **HistGradientBoosting** ✓ | **0.476** | **0.827** | **1.433** | 0.896 |
| RandomForest | 0.510 | 0.801 | 1.557 | 0.897 |
| Lasso | 0.745 | 0.577 | 2.157 | 0.900 |
| Ridge | 0.745 | 0.576 | 2.157 | 0.901 |
| OLS | 0.745 | 0.576 | 2.155 | 0.901 |

Executor metrics determine the empirical winner. RandomForest is blocked as an unqualified recommendation because its generalization gap is 62.45% (train R² = 0.972 vs. test R² = 0.801), indicating overfitting without further tuning.

## How Your Intent Shaped the Recommendation

You asked for a comparison of linear and nonlinear models, diagnostics, and 90% prediction intervals. That profile — interval-aware, medium interpretability priority, uncertainty priority high — meant the system retained Lasso as a reportable baseline alongside the nonlinear winner, and required split-conformal intervals to be calibrated on data disjoint from training. The 90% target coverage was met empirically (0.896) with a meaningfully narrower interval (width 1.433 vs. 2.157 for linear models).

## Trade-offs

HistGradientBoosting delivers substantially better predictive accuracy and tighter intervals than any linear model here, but it is not interpretable in the coefficient sense. Lasso is the right choice if you need to communicate a simple, stable linear summary — just note that its predictive performance is materially weaker on this dataset. RandomForest is a legitimate secondary benchmark but requires complexity tuning before deployment. OLS coefficient interpretation is blocked by severe multicollinearity (max VIF = 637, latitude/longitude pair at r = 0.924) and confirmed heteroscedasticity (Breusch-Pagan p ≈ 5.7×10⁻¹⁸⁷); prediction metrics from OLS are still comparable, but standard errors and p-values require HC3 robust covariance and should not be reported classically.

## Python Workflow (Primary)

Use **scikit-learn** and **MAPIE**, keeping all preprocessing inside a split-aware Pipeline:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import cross_val_score, train_test_split
from mapie.regression import MapieRegressor

# 1. Split: train | calibration | test (never touch test during tuning)
# 2. Fit baseline
lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", LassoCV(cv=5))])
lasso_pipe.fit(X_train, y_train)

# 3. Fit performance candidate
hgb = HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.05, max_depth=5, min_samples_leaf=15
)
hgb.fit(X_train, y_train)

# 4. Split-conformal intervals (calibrate on held-out calibration set)
mapie = MapieRegressor(estimator=hgb, method="base", cv="prefit")
mapie.fit(X_calib, y_calib)
y_pred, y_pi = mapie.predict(X_test, alpha=0.10)  # 90% target coverage

# 5. Report RMSE, R², empirical coverage, average interval width
```

Do not tune or calibrate on the final test split. Preprocessing must

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.