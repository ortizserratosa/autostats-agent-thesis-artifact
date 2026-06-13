# statsmodels Influence and Outlier Measures

Source type: official documentation.

Use in AutoStats-Agent: supports OLS influence diagnostics and Validator blocking.

Key curated points:

- Influence diagnostics help identify observations that disproportionately affect fitted regression results.
- Leverage, studentized residuals, DFFITS, DFBETAS, and Cook's distance are common screening tools.
- Influential points do not automatically imply data errors, but they require reporting and sensitivity analysis.
- Strong parametric claims should be tempered when conclusions depend on a few observations.
- Influence diagnostics complement residual, heteroscedasticity, and multicollinearity checks.

AutoStats rule support: require influence reporting before unqualified OLS summaries.
