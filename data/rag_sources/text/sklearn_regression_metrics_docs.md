# scikit-learn Regression Metrics Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports metric selection for tabular regression and model-comparison reporting.

Key curated points:

- Mean squared error and root mean squared error emphasize large errors more strongly than mean absolute error.
- Mean absolute error is easier to interpret in target units and is less dominated by a small number of large residuals.
- R2 measures variance explained relative to a baseline and can be negative on held-out data.
- Metric choice should match the analytical objective and loss tolerance.
- Metrics alone do not validate coefficient interpretation, causal claims, or uncertainty guarantees.

AutoStats rule support: report RMSE, MAE, R2, baseline comparisons, and Validator caveats instead of declaring a leaderboard winner blindly.
