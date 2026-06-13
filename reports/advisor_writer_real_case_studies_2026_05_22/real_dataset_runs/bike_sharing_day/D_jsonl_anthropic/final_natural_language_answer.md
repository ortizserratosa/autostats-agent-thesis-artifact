Use **HistGradientBoostingRegressor** to predict total_rentals — it is the empirical winner and the advisor-recommended model for this dataset.

The deterministic executor ranked all five candidates on held-out RMSE, R², conformal interval width, and latency. HistGradientBoosting came out on top with a test RMSE of 639 and R² of 0.898, compared to Ridge's RMSE of 836 and R² of 0.826 — roughly a 23.5% RMSE improvement. Keep Ridge as your interpretable baseline for communication purposes; it is the recommended conservative fallback when stakeholders need a simpler model. Both the executor and the advisor independently selected `hist_gradient_boosting`, so the recommendation is consistent. Note that this is a prediction exercise, not a cause-and-effect analysis — no coefficient should be read as a directional mechanism.

---

## Empirical Leaderboard

| Model | Test RMSE | Test R² | Interval Width | Empirical Coverage |
|---|---|---|---|---|
| **HistGradientBoosting** ✓ | 639 | 0.898 | 1,894 | 89.1% |
| RandomForest | 700 | 0.878 | 2,133 | 92.5% |
| Ridge | 836 | 0.826 | 2,379 | 89.1% |
| OLS | 836 | 0.826 | 2,404 | 89.8% |
| Lasso | 837 | 0.825 | 2,332 | 87.8% |

RandomForest is blocked as an unqualified recommendation because its generalization gap is 61%, indicating overfitting without further tuning.

---

## How Your Intent Shaped the Recommendation

You asked for interval-aware output comparing linear and nonlinear models. That drove three decisions: (1) conformal prediction intervals were calibrated on a held-out split disjoint from training; (2) Ridge was retained as the reportable linear baseline rather than dropped; and (3) interval width and empirical coverage were reported alongside RMSE so you can evaluate uncertainty quantification directly.

---

## Trade-offs

HistGradientBoosting achieves the best predictive accuracy and the narrowest conformal intervals (1,894 vs. 2,379 for Ridge), but it is less transparent than a regularized linear model. Ridge is slower to improve with more data but produces stable, communicable coefficients — though severe multicollinearity here (max VIF = 1,316 between `temperature_normalized` and `feeling_temperature_normalized`) means individual Ridge coefficients are still not reliably interpretable. OLS classical inference is fully blocked: the Breusch-Pagan test (p = 1.2 × 10⁻⁹) confirms heteroscedasticity, and 32 observations exceed the Cook's distance threshold.

---

## Software Workflow

**Python (primary path)** using `scikit-learn` and `MAPIE`:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score, train_test_split
from mapie.regression import MapieRegressor

# 1. Keep all preprocessing inside a split-aware Pipeline
pipe_hgb = Pipeline([
    ("scaler", StandardScaler()),
    ("model", HistGradientBoostingRegressor(
        learning_rate=0.05, max_depth=3,
        max_iter=240, min_samples_leaf=10,
        random_state=42))
])

# 2. Compare against RidgeCV baseline
pipe_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RidgeCV(alphas=[0.1, 1.0, 10.0]))
])

# 3. Calibrate split-conformal intervals on a disjoint calibration split
mapie = MapieRegressor(estimator=pipe_hgb, method="base", cv="prefit")
X_train, X_calib, y_train, y_calib = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=42)
pipe_hgb.fit(X_train, y_train)
mapie.fit(X_calib, y_calib)
y_pred, y_pi = mapie.predict(X_test, alpha=0.10)  # 90% target coverage

# 4. Report RMSE, R², empirical coverage, average interval width
```

Do not tune or calibrate on the final test split. All preprocessing must stay inside the pipeline to prevent leakage.

**R (alternative/reproducibility path)** using `tidymodels`, `conformalInference`, and `xgboost`:

```r
library(tidymodels)
library

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.