## Recommendation: Use Ridge Regression (RidgeCV) for Predicting Monthly Energy Use

**Go with Ridge regression as your primary model.** Across the five candidates evaluated on your 180-row energy dataset, Ridge achieved the best balance of held-out accuracy and stability: test R² of 0.948, RMSE of ~23 kWh, and the narrowest conformal prediction intervals (~98 kWh wide) while still hitting 97% empirical coverage against your 90% target.

---

### Why Ridge?

Your dataset has severe multicollinearity — `appliance_index` has a VIF of 24.5 and `floor_area_m2` reaches 20.5. In this situation, plain OLS becomes numerically unstable and its individual coefficients are unreliable for interpretation. Ridge's L2 penalty shrinks correlated coefficients together, stabilizing predictions without discarding any features. ElasticNetCV (combining L1 and L2 penalties) is a close second and worth running in parallel, especially if you later want to explore feature sparsity.

---

### Software Workflow

**Python (primary path):**
1. Build a `ColumnTransformer` to scale numeric features and one-hot encode `heating_type`.
2. Wrap it in a `scikit-learn Pipeline` with `RidgeCV` — this keeps preprocessing inside cross-validation and prevents leakage.
3. Run `ElasticNetCV` in the same pipeline as a parallel candidate.
4. Compare both against `HistGradientBoostingRegressor` on a held-out test split you have not touched during tuning.
5. For prediction intervals, calibrate split conformal residual intervals using **MAPIE** on a calibration split disjoint from training.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV, ElasticNetCV
from mapie.regression import MapieRegressor
```

**R (equally valid path):**
1. Create split-aware resamples with `rsample`.
2. Tune ridge and elastic net via `glmnet` or a `tidymodels` workflow with `tune_grid()`.
3. Report RMSE and R² with `yardstick`; add conformal intervals using `conformalInference`.

---

### Prediction Intervals

Split conformal intervals calibrated on a held-out calibration set (36 observations here) achieved **97.2% empirical coverage** at a target of 90%, with average interval widths around ±49 kWh on each side. These are marginal coverage guarantees under exchangeability — they do not guarantee coverage for every subgroup or future distribution shift. This is a prediction exercise, not a cause-and-effect analysis.

---

### Diagnostics & Caveats

- **Multicollinearity is real:** Max VIF = 24.5. Do not interpret individual Ridge coefficients as stable effect sizes — use them for prediction only.
- **Influential observations:** 6 data points exceed the Cook's distance screening threshold. Run a sensitivity check by refitting without them and comparing predictions.
- **Random Forest is blocked as a primary candidate:** Its generalization gap was 67%, indicating severe overfitting on this dataset size. It should not be used without substantial complexity tuning.
- **HistGradientBoosting** showed a much larger generalization gap and wider intervals than Ridge — retain only if validation on new data shows a material gain.
- **Do not use the test set for any preprocessing, tuning, or model selection decisions.**

---

### Evidence Used

This recommendation draws on `sklearn_ridgecv_docs` and `r_glmnet_docs` for regularization implementation guidance, and `mapie_regression_docs` and `r_conformal_inference_docs` for conformal interval calibration procedures.

---

### Practical Next Steps

1. Fit `RidgeCV` and `ElasticNetCV` inside a leakage-free pipeline and record the selected alpha values.
2. Run the same pipeline in R with `glmnet` to cross-check results.
3. Produce conformal prediction intervals on the calibration split and report empirical coverage alongside interval width.
4. Investigate the 6 high-influence observations — check whether they represent genuine data points or recording errors.
5. If a nonlinear model is later needed, revisit `HistGradientBoostingRegressor` with stricter regularization and a larger dataset.