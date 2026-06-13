## Recommendation: Start with regularized linear models, then challenge with gradient boosting

**Use RidgeCV or ElasticNetCV as your primary model** for predicting `annual_claim_cost`. These are the validated defaults for this regression task. Once you have a solid baseline, bring in `HistGradientBoostingRegressor` as a serious challenger — it scored notably better on the held-out test set (R² ≈ 0.81, RMSE ≈ 265) compared to Ridge (R² ≈ 0.11, RMSE ≈ 573), which suggests meaningful nonlinearity in your data. Keep in mind this is a prediction exercise, not a cause-and-effect analysis.

---

### Why these models?

Regularized linear models (RidgeCV, ElasticNetCV) are the conservative, interpretable starting point: penalty selection is cross-validated automatically, they handle moderate multicollinearity gracefully (your VIFs reach ~8 for `telematics_score`), and coefficients are at least readable — though not interpretable as cause-and-effect. The gradient boosting challenger (`HistGradientBoostingRegressor`) earned its place because the validation leaderboard showed a large, material gain over the linear baseline, consistent with nonlinear patterns in the features. Random forest is available as a secondary benchmark, but its generalization gap (~65%) flags overfitting risk and it should not be used without further tuning.

---

### R workflow (primary)

```r
library(glmnet)
library(tidymodels)
library(rsample)
library(yardstick)
library(conformalInference)

# 1. Create split-aware resamples
set.seed(42)
splits <- initial_split(claims_data, prop = 0.6)
train_data <- training(splits)
test_data  <- testing(splits)
cv_folds   <- vfold_cv(train_data, v = 5)

# 2. Define preprocessing recipe (inside resamples)
rec <- recipe(annual_claim_cost ~ ., data = train_data) |>
  update_role(policy_id, new_role = "id") |>
  step_dummy(all_nominal_predictors()) |>
  step_normalize(all_numeric_predictors())

# 3. Tune ridge and elastic net via glmnet / tidymodels
ridge_spec <- linear_reg(penalty = tune(), mixture = 0) |>
  set_engine("glmnet")

enet_spec  <- linear_reg(penalty = tune(), mixture = tune()) |>
  set_engine("glmnet")

# Fit, tune, and compare RMSE/R² with yardstick
# 4. Report conformal prediction intervals on a held-out calibration split
#    using conformalInference for marginal coverage
```

---

### Python workflow (comparison / reproducibility)

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from mapie.regression import MapieRegressor

# Keep ALL preprocessing inside the pipeline — never fit on test data
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(drop="first"), categorical_cols)
])

ridge_pipe = Pipeline([("pre", preprocessor), ("model", RidgeCV(cv=5))])
enet_pipe  = Pipeline([("pre", preprocessor), ("model", ElasticNetCV(cv=5))])

# Compare against gradient boosting challenger
gbdt = HistGradientBoostingRegressor(
    learning_rate=0.05, max_depth=3, max_iter=240, min_samples_leaf=10
)

# Conformal prediction intervals (split conformal, marginal coverage)
mapie = MapieRegressor(estimator=gbdt, method="base", cv="split")
mapie.fit(X_cal, y_cal)
y_pred, y_intervals = mapie.predict(X_test, alpha=0.10)
```

---

### Prediction intervals

Split conformal prediction intervals are available for any finalist model. The gradient boosting model achieved empirical coverage of **95.3%** on the test set with an average interval width of ~917 currency units (targeting 90% coverage). Ridge achieved only 84.4% empirical coverage with much wider intervals (~1,569 units), which is another signal that the linear model is misspecified for this data. Remember: split conformal intervals provide **marginal** coverage under exchangeability — they do not guarantee coverage for every subgroup or region of the feature space.

---

### Diagnostics and caveats

Several important flags from your data:

- **Heteroscedasticity detected** (Breusch-

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.