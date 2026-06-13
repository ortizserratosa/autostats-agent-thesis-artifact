**Use Ridge regression (RidgeCV) as your primary model for predicting monthly energy consumption.**

Ridge is the right choice here because your dataset has severe multicollinearity — `appliance_index` and `floor_area_m2` have VIF scores of 24.5 and 20.5 respectively — which makes plain OLS coefficient estimates unstable. Ridge's L2 penalty shrinks correlated predictors together, stabilizing predictions without sacrificing much accuracy. On your held-out test set, Ridge achieved R² = 0.948 and RMSE ≈ 23 kWh, essentially matching OLS and Lasso while being the most defensible choice under those collinearity conditions. ElasticNetCV is a close second and worth running as a cross-check.

---

**R workflow (primary path)**

```r
library(glmnet)
library(tidymodels)
library(rsample)
library(yardstick)
library(conformalInference)

# 1. Create train/calibration/test splits with rsample
set.seed(42)
splits     <- initial_split(df, prop = 0.6)
train_data <- training(splits)
test_data  <- testing(splits)
cal_split  <- initial_split(train_data, prop = 0.75)
train_fit  <- training(cal_split)
cal_data   <- testing(cal_split)

# 2. Tune ridge via glmnet or a tidymodels workflow
ridge_spec <- linear_reg(penalty = tune(), mixture = 0) %>%
  set_engine("glmnet")

wf <- workflow() %>%
  add_formula(monthly_energy_kwh ~ .) %>%
  add_model(ridge_spec)

cv_folds <- vfold_cv(train_fit, v = 5)
tuned    <- tune_grid(wf, resamples = cv_folds,
                      grid = grid_regular(penalty(), levels = 30))
best_wf  <- finalize_workflow(wf, select_best(tuned, "rmse"))
final_fit <- fit(best_wf, train_fit)

# 3. Report RMSE and R² on test set
preds <- predict(final_fit, test_data) %>% bind_cols(test_data)
metrics(preds, truth = monthly_energy_kwh, estimate = .pred)

# 4. Conformal prediction intervals (marginal coverage)
# Use conformalInference on the calibration split for split conformal intervals
```

**Python path (comparison / reproducibility)**

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV, ElasticNetCV
from mapie.regression import MapieRegressor

# Build pipeline with preprocessing inside CV
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(drop="first"), ["heating_type"])
])

pipe = Pipeline([("pre", preprocessor), ("model", RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]))])
pipe.fit(X_train, y_train)

# Conformal intervals via MAPIE on a held-out calibration split
mapie = MapieRegressor(pipe, method="base", cv="prefit")
mapie.fit(X_cal, y_cal)
y_pred, y_pi = mapie.predict(X_test, alpha=0.10)
```

---

**Prediction intervals**

Split conformal intervals were calibrated on a 36-observation hold-out set. Ridge achieved empirical coverage of **97.2%** against a 90% target, with average interval width ≈ 98.4 kWh. These are marginal coverage guarantees under exchangeability — they do not guarantee coverage for every subgroup or future distribution shift.

---

**Diagnostics and caveats**

- **Multicollinearity is real but managed:** max VIF = 24.5 means you should not read individual Ridge coefficients as independent effects on energy use. This is a prediction model, not a cause-and-effect analysis.
- **Six influential observations** exceed the Cook's distance screening threshold. Run a sensitivity check by refitting without them and comparing predictions.
- **Random Forest is blocked** as an MVP recommendation: its generalization gap was 67%, indicating overfitting on this dataset size. HistGradientBoosting performed better (R² = 0.81) but still well below Ridge, so tree models are secondary candidates only if you have a strong domain reason to expect nonlinearity.
- **OLS coefficient interpretation is blocked** due to multicollinearity — use Ridge or ElasticNet for any predictive claims.
- Keep all preprocessing (scaling, encoding) strictly inside the cross-validation loop to avoid data leakage.

---

**Evidence used:** Regularization guidance draws on `sklearn_ridge_docs` and `r