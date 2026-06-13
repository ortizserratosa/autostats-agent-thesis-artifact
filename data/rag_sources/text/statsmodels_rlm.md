# statsmodels Robust Linear Models

Source type: official documentation.

Use in AutoStats-Agent: supports robust regression alternatives under outliers.

Key curated points:

- Robust linear models reduce sensitivity to outliers through robust norms and weighting.
- They are useful sensitivity tools when OLS residuals show influential observations or heavy tails.
- Robust regression is not a substitute for understanding data quality, leverage, or model misspecification.
- Results should be compared with OLS and regularized baselines under the same validation design.
- Robust methods address outlier sensitivity, not arbitrary causal or predictive validity.

AutoStats rule support: recommend robust regression as sensitivity analysis when influence diagnostics are problematic.
