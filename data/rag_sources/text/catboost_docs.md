# CatBoost Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports optional categorical-aware gradient-boosting comparison.

Key curated points:

- CatBoost is a gradient boosting library with native categorical feature support.
- It can be strong for tabular data, especially with categorical predictors, but it still requires held-out validation.
- Parameters controlling iterations, learning rate, depth, regularization, and early stopping should be recorded.
- Categorical encoding choices can leak target information if not handled by the library or pipeline correctly.
- Dependency availability should remain optional for AutoStats-Agent.

AutoStats rule support: include CatBoost as a future optional extension with leakage checks and validation gates.
