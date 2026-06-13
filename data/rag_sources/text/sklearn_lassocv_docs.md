# scikit-learn LassoCV Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports sparse linear model comparison.

Key curated points:

- LassoCV selects the L1 penalty through cross-validation.
- Lasso can set coefficients exactly to zero, making it useful for sparse prediction when the objective supports feature selection.
- With strongly correlated predictors, selected features can be unstable, so sparsity should not be overinterpreted.
- Scaling and split-aware preprocessing remain important.
- Lasso should be compared with Ridge and ElasticNet under the same validation design.

AutoStats rule support: allow LassoCV as an admissible model family, but require stability caveats under collinearity.
