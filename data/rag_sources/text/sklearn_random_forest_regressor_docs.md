# scikit-learn RandomForestRegressor Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports nonlinear tree-ensemble baselines and overfitting diagnostics.

Key curated points:

- Random forests average many decision trees to reduce variance relative to a single tree.
- Hyperparameters such as max_depth, min_samples_leaf, max_features, and n_estimators control flexibility and computation.
- Out-of-bag evaluation can be useful, but it does not replace a clearly defined validation protocol.
- Flexible forests can overfit small or noisy tabular datasets if complexity is not controlled.
- Feature importance requires caution, especially with correlated features.

AutoStats rule support: allow tuned forests as candidate predictors, but block unqualified recommendations when generalization gap is large.
