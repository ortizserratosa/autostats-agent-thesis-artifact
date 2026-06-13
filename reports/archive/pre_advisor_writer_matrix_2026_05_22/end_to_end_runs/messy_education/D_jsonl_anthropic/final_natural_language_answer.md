## Recommendation: Use Ridge Regression (RidgeCV) for Predicting Final Exam Scores

**Start with Ridge regression** — it's the best-validated model for your dataset and the right default given the multicollinearity present in your predictors.

---

### Why Ridge?

Your data has severe multicollinearity: `attendance_rate` (VIF = 30.8), `prior_gpa` (VIF = 28.1), and `parent_education_years` (VIF = 22.4) are all highly collinear. Ridge regression handles this by shrinking coefficients in a stable, cross-validated way. On your held-out test set, Ridge achieved the best performance across all candidates — **RMSE = 5.85, R² = 0.67** — with a narrow generalization gap (0.22), meaning it generalises well from training to test data. Plain OLS performed noticeably worse (RMSE = 6.57, R² = 0.59) and is blocked for coefficient interpretation due to the multicollinearity and 17 influential observations detected in diagnostics. This is a prediction task, not a cause-and-effect analysis, so coefficient magnitudes should not be interpreted as explanations.

---

### R Workflow (Primary Path)

Use **`glmnet`** and **`tidymodels`** as your main implementation:

```r
library(tidymodels)
library(glmnet)
library(rsample)
library(yardstick)
library(conformalInference)

# 1. Create split-aware resamples
set.seed(42)
splits     <- initial_split(data, prop = 0.6, strata = final_exam_score)
train_data <- training(splits)
test_data  <- testing(splits)
cv_folds   <- vfold_cv(train_data, v = 5)

# 2. Define preprocessing recipe (inside CV — no leakage)
rec <- recipe(final_exam_score ~ ., data = train_data) |>
  update_role(student_id, new_role = "ID") |>
  update_role(enrollment_date, new_role = "ID") |>
  step_impute_median(all_numeric_predictors()) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_novel(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors()) |>
  step_normalize(all_numeric_predictors())

# 3. Ridge model with tuned penalty
ridge_spec <- linear_reg(penalty = tune(), mixture = 0) |>
  set_engine("glmnet")

wf <- workflow() |> add_recipe(rec) |> add_model(ridge_spec)

# 4. Tune and select best alpha
ridge_res  <- tune_grid(wf, resamples = cv_folds,
                        grid = grid_regular(penalty(), levels = 30))
best_params <- select_best(ridge_res, metric = "rmse")
final_wf    <- finalize_workflow(wf, best_params)
final_fit   <- last_fit(final_wf, splits)

# 5. Report metrics
collect_metrics(final_fit)  # RMSE and R² on held-out test set
```

For **conformal prediction intervals** (90% marginal coverage target), use a held-out calibration split with `conformalInference` after fitting the final model. Keep the calibration set completely separate from training and tuning.

---

### Prediction Intervals

Ridge achieved **empirical coverage of 95.8%** on the test set with an average interval width of **±21.8 points** using split conformal residuals. These intervals provide marginal coverage under the exchangeability assumption — they do not guarantee coverage for every subgroup or school individually. Set your target coverage to 90% and verify empirical coverage on the calibration split before reporting intervals.

---

### Python Path (Comparison / Reproducibility)

If you need to reproduce results in Python, use `scikit-learn` with a `Pipeline` containing `StandardScaler` + `RidgeCV`, and `MAPIE` for conformal intervals. Keep all preprocessing inside the pipeline to prevent data leakage.

---

### Diagnostics & Caveats

| Issue | Detail |
|---|---|
| Multicollinearity | Max VIF = 30.8 — Ridge required; OLS coefficients are unstable |
| Influential observations | 17 rows exceed Cook's distance threshold — run sensitivity checks |
| High-cardinality categorical | `school_name` has 45 levels — consider grouped or rare-level encoding |
| Missing data | `prior_absences` is 50% missing; `tutoring_hours` ~9% missing — impute inside CV |
| OLS blocked | Coefficient interpretation from plain OLS is unreliable here |
| Coverage caveat | Split conformal intervals support marginal, not conditional, coverage |

**Secondary candidates** worth benchmarking: `HistGradient

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.