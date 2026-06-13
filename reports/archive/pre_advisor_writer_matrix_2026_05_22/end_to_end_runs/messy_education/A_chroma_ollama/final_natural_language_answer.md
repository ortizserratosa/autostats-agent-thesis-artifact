We recommend using either Ridge or ElasticNet regression, implemented with R's `glmnet` or `tidymodels` or Python's scikit-learn. Given your request for an R workflow, we’ll prioritize that approach. These models are a good starting point because they stabilize predictions when you have correlated predictors, which we detected in your data (max VIF of 30.77).

**R Workflow:** Use the `glmnet` or `tidymodels` packages in R. First, create split-aware resamples with `rsample`. Then, use `glmnet` or a `tidymodels` workflow for tuning Ridge or Elastic Net. Report your RMSE and R2 scores.

**Python Workflow (for comparison):** You can achieve the same with Python's scikit-learn. Build a `ColumnTransformer` for preprocessing, then fit `RidgeCV` and `ElasticNetCV` inside a `Pipeline` with cross-validation. Compare against `HistGradientBoostingRegressor` and `RandomForestRegressor` on a held-out test split.

To estimate prediction intervals, you can calibrate split conformal residual intervals on data separate from your training data using the `conformalInference` package in R or MAPIE in Python.

**Important Notes:** Because of the detected multicollinearity, interpreting individual OLS coefficients is unreliable. Also, keep preprocessing inside the cross-validation pipeline and avoid tuning or calibrating on the final test set. Tree and GBDT candidates should be retained only when validation shows a material gain over simpler baselines. Ordinary split conformal prediction supports marginal coverage under exchangeability, not unrestricted conditional coverage. This is a prediction model, and the results should not be interpreted as cause-and-effect relationships.

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.