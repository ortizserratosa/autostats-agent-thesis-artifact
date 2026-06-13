We recommend using a HistGradientBoostingRegressor for predicting your target variable with 90% prediction intervals. This model showed a material improvement in RMSE compared to simpler alternatives like RidgeCV and ElasticNetCV.

**Here's a breakdown of why and how:**

*   **Why HistGradientBoostingRegressor?** It performed best based on held-out metrics, offering a good balance between accuracy and the ability to generate prediction intervals. While it’s less interpretable than simpler linear models, its predictive power is prioritized in your request.
*   **What about other options?** We considered RidgeCV/ElasticNetCV (for interpretability), RandomForestRegressor, and OLS regression. However, HistGradientBoostingRegressor outperformed them based on the metrics we evaluated.
*   **How to implement:** You can use either a Python workflow with scikit-learn and MAPIE or an R workflow using tidymodels and conformalInference. The Python path is generally recommended for ease of implementation.

**Important Considerations:**

*   **Multicollinearity & Inference:** Be aware that the dataset has high multicollinearity, which limits how much you can interpret individual coefficients from linear models. Also, heteroscedasticity means standard errors from classical OLS inference are unreliable; use robust covariance methods if those inferences are needed.
*   **Influential Observations:** The data contains influential observations that could impact model stability.
*   **Generalization:** While HistGradientBoostingRegressor performed well on the test set, it's important to monitor its performance in production and retrain as necessary.

**Next Steps:**

1.  **Implement the recommended workflow (Python or R).**
2.  **Evaluate diagnostic metrics.** Pay close attention to multicollinearity, heteroscedasticity, and influential observations.
3.  **Report RMSE, R2, empirical coverage, and average interval width.**

Evidence used: sklearn_linear_model_user_guide, sklearn_ridge_docs, and sklearn_ridgecv_docs.