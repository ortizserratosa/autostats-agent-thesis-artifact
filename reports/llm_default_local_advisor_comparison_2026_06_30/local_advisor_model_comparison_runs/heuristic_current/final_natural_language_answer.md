We recommend starting with a regularized linear model like Ridge or ElasticNet using either Python (scikit-learn) or R (glmnet/tidymodels). The executor found that a gradient boosting model (`hist_gradient_boosting`) performed better, so it should be compared against your chosen baseline.

**Here's how to proceed:**

1.  **Build a pipeline:** Create a scikit-learn Pipeline or use tidymodels in R to combine preprocessing (like scaling numeric features and handling categorical variables) with RidgeCV or ElasticNetCV for tuning.
2.  **Compare models:** Evaluate both the regularized linear model and `hist_gradient_boosting` on a held-out test set, focusing on RMSE and R-squared.
3.  **Consider intervals:** If you need prediction intervals, calibrate split conformal residual intervals using data separate from your training set.

Keep in mind that while gradient boosting showed better performance, the regularized linear models are more interpretable and stabilize predictions when dealing with correlated predictors (like latitude and longitude here). Also, be aware of heteroscedasticity; it affects classical inference but not prediction metrics themselves. Finally, due to high multicollinearity, individual coefficient interpretations from OLS regression are unreliable.

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.