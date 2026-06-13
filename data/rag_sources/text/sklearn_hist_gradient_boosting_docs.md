# scikit-learn HistGradientBoostingRegressor Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports the planned nonlinear/GBDT tabular regression benchmark.

Key curated points:

- Histogram gradient boosting is a tree-boosting estimator designed for efficient tabular learning.
- Learning rate, max_iter, max_leaf_nodes, regularization, and early stopping shape bias-variance behavior.
- It can model nonlinearities and interactions that linear baselines miss.
- Validation must guard against overfitting and tuning-on-test leakage.
- Monotonic constraints and missing-value handling can matter for applied workflows.

AutoStats rule support: include HistGradientBoostingRegressor in the next benchmark with latency, CV metrics, and Validator caveats.
