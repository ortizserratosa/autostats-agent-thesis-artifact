# scikit-learn Pipeline Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports leakage prevention and reproducible preprocessing.

Key curated points:

- Pipeline chains transformers and a final estimator so that fit and predict use the same ordered operations.
- In cross-validation, each transformer in the Pipeline is fit only on the training fold, reducing leakage from preprocessing.
- Pipelines make parameter search auditable because preprocessing and estimator parameters share a single namespace.
- ColumnTransformer and Pipeline together are appropriate for mixed numeric/categorical tabular workflows.
- Target-derived features and hand-built preprocessing outside the split still require explicit leakage checks.

AutoStats rule support: any workflow with scaling, feature selection, imputation, encoding, or tuning should prefer split-aware pipelines.
