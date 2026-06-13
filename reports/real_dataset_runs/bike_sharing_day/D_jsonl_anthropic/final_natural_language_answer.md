Start with regularized linear models — specifically RidgeCV and ElasticNetCV — as your safe, interpretable baseline for predicting daily bike rentals, then use HistGradientBoostingRegressor as a well-validated challenger that outperformed all linear models on the held-out test set.

## Why these models

Your dataset has severe multicollinearity (max VIF = 1,316 between `temperature_normalized` and `feeling_temperature_normalized`) and confirmed heteroscedasticity (Breusch-Pagan p = 1.2e-09). These two issues together mean that plain OLS coefficient interpretation is unreliable and classical standard errors are invalid. Ridge and ElasticNet handle multicollinearity by shrinking correlated coefficients, and their penalty is selected automatically through cross-validation, making them a conservative and defensible starting point. On the runtime leaderboard, HistGradientBoosting achieved the best held-out R² (0.898) and RMSE (639) versus Ridge's R² of 0.826 and RMSE of 836, so it earns a serious challenger role — but note that RandomForest showed a 61% generalization gap and is blocked from an unqualified recommendation until you tune its complexity.

## R workflow (primary)

Use `rsample` to create a proper train/calibration/test split, then tune ridge and elastic net with `glmnet` or a `tidymodels` workflow. Report RMSE and R² from `yardstick` on the held-out test fold only. For prediction intervals, calibrate split conformal residual intervals on the calibration split (146 observations are already set aside) using `conformalInference`. Keep all preprocessing — scaling, any encoding — inside the resampling loop so it never sees test data.

```r
library(tidymodels)
library(glmnet)
library(conformalInference)

# 1. Create split-aware resamples with rsample
# 2. Tune ridge/elastic net via glmnet or workflows
# 3. Evaluate with yardstick (RMSE, R²)
# 4. Calibrate conformal intervals on the held-out calibration split
```

## Python workflow (comparison / reproducibility)

Build a `ColumnTransformer` + `Pipeline` in scikit-learn, fit `RidgeCV` and `ElasticNetCV` inside it, then compare against `HistGradientBoostingRegressor`. Wrap the selected model with MAPIE for split conformal intervals calibrated on data disjoint from training. Never touch the test split during preprocessing or tuning.

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import HistGradientBoostingRegressor
from mapie.regression import MapieRegressor
```

## Prediction intervals

Split conformal intervals were calibrated on 146 held-out observations targeting 90% marginal coverage. Empirical coverage on the test set was 89.1% for both Ridge and HistGradientBoosting. HistGradientBoosting produced narrower intervals (average width ≈ 1,894) compared to Ridge (≈ 2,379), which is a meaningful practical advantage. Be aware that split conformal prediction guarantees marginal coverage under exchangeability — it does not guarantee coverage conditional on specific feature values or time periods.

## Diagnostics and caveats

- **Multicollinearity**: Drop or merge one of the two temperature features before fitting linear models, or rely on Ridge/ElasticNet shrinkage to handle the redundancy. Do not interpret individual linear coefficients as stable effect estimates.
- **Heteroscedasticity**: If you report any linear model inference (standard errors, p-values), use HC3 robust covariance. Prediction metrics like RMSE remain valid regardless.
- **Influential observations**: 32 observations exceed the Cook's distance screening threshold. Run a sensitivity check by refitting without the most influential points and comparing predictions.
- **Time structure**: The `date` column suggests temporal ordering. Consider whether a random train/test split is appropriate or whether a time-based split better reflects your deployment scenario.
- **This is prediction, not cause-and-effect analysis**: Nothing here establishes that any feature drives rentals; the models are optimized for predictive accuracy only.

## Evidence used

The regularized linear model workflow is grounded in `sklearn_ridgecv_docs` and `r_glmnet_docs`; conformal interval calibration follows `mapie_regression_docs` and `r_conformal_inference_docs`; the ensemble challenger is supported by `sklearn_hist_gradient_boosting_docs` and `gbdt_vs_dl_tabular`.

## Practical next steps

1. Drop or consolidate `feeling_temperature_normalized` and `temperature_normalized` (correlation = 0.997) and recheck VIFs before finalizing features.
2. Fit RidgeCV and ElasticNetCV as your baseline; record cross-validated RMSE and the selected alpha.
3. Fit HistGradientBoosting with the same split and compare held-