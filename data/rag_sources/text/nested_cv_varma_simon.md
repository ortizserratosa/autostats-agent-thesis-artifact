# Varma and Simon Nested Validation - Curated Local Notes

Source ID: `nested_cv_varma_simon`
Source URL: https://doi.org/10.1186/1471-2105-7-91
Evidence status: ingested_text

Model selection can bias performance estimates when the same data are used for both selecting hyperparameters and estimating final performance. Nested validation separates inner model selection from outer performance estimation.

Implementation rule: when comparing tuned models, use a validation design that avoids selecting and evaluating on the same held-out observations. For smaller MVP workflows, a clearly separated train/calibration/test or train/validation/test split can be acceptable when nested CV is too expensive.

Caveat: cross-validation estimates have uncertainty and can be optimistic if preprocessing, feature selection, or hyperparameter choices leak across folds.
