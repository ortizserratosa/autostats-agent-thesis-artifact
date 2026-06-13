# LightGBM Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports optional gradient-boosting model comparison.

Key curated points:

- LightGBM is a gradient boosting framework for decision-tree ensembles.
- It is often strong on tabular data but exposes many tuning knobs that require careful validation.
- Parameters controlling leaves, depth, learning rate, regularization, subsampling, and early stopping affect overfitting.
- Categorical handling and missing values should be documented when used.
- Dependency availability should be optional for the MVP benchmark.

AutoStats rule support: treat LightGBM as an optional extension, not a required dependency or automatic winner.
