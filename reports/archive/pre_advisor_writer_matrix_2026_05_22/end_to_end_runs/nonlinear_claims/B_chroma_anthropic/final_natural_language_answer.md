## Recommendation: Start with Regularized Linear Models (RidgeCV / ElasticNetCV), then challenge with HistGradientBoosting

**Use RidgeCV or ElasticNetCV as your primary model** for predicting `annual_claim_cost`. These are the validated defaults for this regression task. Once you have a solid baseline, bring in `HistGradientBoostingRegressor` as a serious challenger — it showed the strongest held-out performance on your data (test R² ≈ 0.81, RMSE ≈ 265), but it needs to be validated carefully before replacing the simpler baseline.

---

### Why these models?

Regularized linear models are the conservative, interpretable starting point: penalty selection is cross-validated automatically, they handle moderate multicollinearity (your VIFs reach ~8 for `telematics_score`), and they generalize reliably on small-to-medium tabular datasets like yours (320 rows). The linear models here showed a much smaller generalization gap than the tree ensembles, which matters when data is limited.

The gradient boosting candidate (`HistGradientBoosting`) earned its place as a challenger because it captured nonlinear structure the linear models missed — your OLS R² was only ~0.58 on training data, suggesting the relationships in this dataset are genuinely nonlinear. However, treat its test results as promising, not final, until you've validated with proper resampling.

**Random Forest is blocked as an unqualified recommendation** — its generalization gap was ~65%, indicating overfitting that requires tuning before it can be trusted.

---

### Software workflow

**R (primary path):**
1. Create split-aware resamples with `rsample` — keep your 192/64/64 train/calibration/test split intact.
2. Tune ridge and elastic net using `glmnet` or a `tidymodels` workflow; use `cv.glmnet` for automatic penalty selection.
3. Evaluate with `yardstick` (RMSE, R²) on the held-out test set only.
4. For prediction intervals, use `conformalInference` to calibrate split conformal residual intervals on the calibration split (disjoint from training).
5. Report empirical coverage alongside interval width — your target coverage is 90%.

**Python (comparison/reproducibility path):**
1. Build a `ColumnTransformer` for numeric scaling and categorical encoding, wrapped in a `Pipeline`.
2. Fit `RidgeCV` and `ElasticNetCV` inside the pipeline with cross-validation; never let preprocessing see the test set.
3. Challenge with `HistGradientBoostingRegressor` on the same untouched test split.
4. Use `MAPIE` to calibrate split conformal intervals on the held-out calibration set.

---

### Prediction intervals

Split conformal prediction (via `conformalInference` in R or `MAPIE` in Python) gives you **marginal coverage** — meaning roughly 90% of new predictions will fall within the interval across the population, under the assumption that new observations are exchangeable with your training data. This is a prediction guarantee, not a cause-and-effect claim. It does **not** guarantee coverage for specific subgroups or conditional on particular feature values.

From the leaderboard, the gradient boosting model achieved empirical coverage of 95.3% with an average interval width of ~917 — notably tighter than the linear models (~1,570). The linear models only reached 84% empirical coverage, falling short of the 90% target, which is another signal that they're missing structure in this data.

---

### Diagnostics and caveats

Several important flags from your data:

- **Heteroscedasticity detected** (Breusch-Pagan p = 0.042): classical OLS standard errors are not valid. If you use OLS for any inference, you must use HC3 robust covariance. Prediction metrics (RMSE, R²) remain usable regardless.
- **13 influential observations** exceed the Cook's distance screening threshold. Run influence diagnostics (`OLSInfluence` in Python, `influence.measures` in R) and check whether results change materially when these are excluded.
- **3 high-leverage points** detected — worth inspecting for data entry errors or genuine outliers.
- **`policy_id` is an ID column** — exclude it from all models.
- Coefficient values from regularized models reflect penalized prediction weights, not cause-and-effect relationships between features and claim cost.
- The gradient boosting model's train R² (~0.97) vs. test R² (~0.81) shows some overfitting; monitor this with cross-validation before deploying.

---

### Evidence used

Guidance on regularized linear model selection and cross-validation draws from `sklearn_ridgecv_docs` and `r_glmnet_docs`; conformal prediction interval calibration is grounded in `mapie_regression_docs` and `r_conformal_inference_docs`; gradient boosting as a nonlinear tabular challenger is supported by `sklearn_hist_gradient_boosting_docs` and `gbdt