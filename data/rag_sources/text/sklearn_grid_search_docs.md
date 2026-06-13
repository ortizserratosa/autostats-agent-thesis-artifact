# scikit-learn GridSearchCV Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports model selection, hyperparameter search, and benchmark design.

Key curated points:

- GridSearchCV evaluates parameter combinations with cross-validation on the training data.
- The best estimator is selected according to a scoring rule, so the reported score is a model-selection result, not a neutral test estimate.
- Nested cross-validation or a final untouched test set is needed when the goal is unbiased performance estimation after tuning.
- Pipelines are the preferred way to tune preprocessing and estimator parameters together without leaking validation information.
- Multiple metrics can be recorded, but the refit metric should be explicit.

AutoStats rule support: hyperparameter tuning must be separated from final validation and should record the scoring function and search space.
