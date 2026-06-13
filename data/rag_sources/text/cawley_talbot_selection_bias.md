# Cawley and Talbot Model Selection Bias

Source type: open-access paper.

Use in AutoStats-Agent: supports warnings about overfitting during model selection and biased performance estimates.

Key curated points:

- Model selection itself can overfit the validation criterion.
- Comparing many algorithms or hyperparameters increases the risk that the selected model has an optimistically biased validation score.
- Performance evaluation should account for the selection process, often with nested cross-validation or an untouched test set.
- The paper is central evidence against treating a tuned cross-validation score as an unbiased final estimate.

AutoStats rule support: require nested validation or final holdout reporting when a workflow performs broad model selection.
