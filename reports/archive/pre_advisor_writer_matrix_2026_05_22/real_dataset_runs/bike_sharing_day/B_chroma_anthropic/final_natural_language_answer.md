Start with regularized linear models — specifically RidgeCV and ElasticNetCV — as your safe default for predicting `total_rentals`, but treat HistGradientBoostingRegressor as a strong challenger that earned the best held-out score in this run.

## Why these models

Your dataset has severe multicollinearity: `temperature_normalized` and `feeling_temperature_normalized` have a pairwise correlation of 0.997 and VIFs of 1,157 and 1,316 respectively. That makes plain OLS coefficient interpretation unreliable and blocks classical p-value claims. Ridge and ElasticNet shrink correlated predictors together, stabilizing predictions without requiring you to drop features manually. On top of that, a Breusch-Pagan test (p ≈ 1.2 × 10⁻⁹) confirms heteroscedasticity, so any OLS standard errors you report must use HC3 robust covariance — classical standard errors are not defensible here.

HistGradientBoosting achieved the best test R² (0.898) and lowest RMSE (639) in the leaderboard, compared to Ridge's R² of 0.826 and RMSE of 836. That gap is material, so keep it as an active challenger rather than a curiosity. RandomForest showed a 61% generalization gap (train R² 0.981 vs. test R² 0.878), which flags overfitting — use it only as a benchmark after tuning, not as a primary recommendation.

## R workflow (main path)

Use `rsample` to create a proper train/calibration/test split, then tune ridge and elastic net with `glmnet` or a `tidymodels` workflow. Report RMSE and R² from `yardstick` on the held-out test fold only. For prediction intervals, calibrate split conformal residuals on the calibration split using `conformalInference`. Keep preprocessing (scaling, encoding) inside the resampling loop so no test-set information leaks into tuning.

```r
library(tidymodels); library(glmnet); library(conformalInference)
# 1. rsample::initial_split() → training / test
# 2. rsample::validation_split() or vfold_cv() on training only
# 3. workflow() + tune_grid() for ridge/elastic net alpha
# 4. final_fit() on full training set
# 5. conformal calibration on a held-out calibration slice
```

## Python workflow (comparison / reproducibility path)

Build a `ColumnTransformer` + `Pipeline` in scikit-learn, fit `RidgeCV` and `ElasticNetCV` inside the pipeline so scaling never sees test data, then compare against `HistGradientBoostingRegressor`. For prediction intervals, use MAPIE on a calibration split that is disjoint from training.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import HistGradientBoostingRegressor
from mapie.regression import MapieRegressor
```

## Prediction intervals

Split conformal prediction was calibrated on 146 held-out observations. The empirical coverages were: HistGradientBoosting 89.1% (target 90%), Ridge 89.1%, RandomForest 92.5%. Interval widths were 1,894 (HGBT), 2,379 (Ridge), and 2,133 (RF). These are marginal coverage guarantees under exchangeability — they do not guarantee coverage for every subgroup or time window, and this is a prediction exercise, not a cause-and-effect analysis.

## Diagnostics and caveats

- **Multicollinearity**: max VIF = 1,316. Do not interpret individual coefficients as stable feature-level effects.
- **Heteroscedasticity**: confirmed. Use HC3 robust covariance if you report any linear-model inference; classical standard errors are blocked.
- **Influential observations**: 32 points exceed the Cook's distance screening threshold. Run sensitivity checks before drawing strong conclusions from any single observation.
- **Random Forest overfitting**: generalization gap of 61% means the default configuration is too flexible; tune `max_depth` and `min_samples_leaf` before using it seriously.
- **Time column**: `date` was detected but not used as a structured feature here. If temporal ordering matters for your use case, consider time-aware cross-validation splits.

## Evidence used

The regularized linear model defaults are grounded in `sklearn_ridgecv_docs` and `r_glmnet_docs`; the conformal interval calibration procedure follows `mapie_regression_docs` and `r_conformal_inference_docs`.

## Practical next steps

1. Run the R or Python workflow above with a fixed random seed (42 was used here) to reproduce the leaderboard.
2. Compare RidgeCV/ElasticNetCV against HistGradientBoosting on your own validation fold — if HGBT's ~