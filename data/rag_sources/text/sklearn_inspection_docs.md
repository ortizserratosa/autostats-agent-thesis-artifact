# scikit-learn Inspection Documentation - Curated Local Notes

Source ID: `sklearn_inspection_docs`
Source URL: https://scikit-learn.org/stable/inspection.html
Evidence status: ingested_text

Model inspection tools such as permutation importance, partial dependence, and related visual diagnostics can help describe model behavior. These tools should be interpreted as associations within the fitted model, not as causal effects.

Implementation rule: compute inspection diagnostics on held-out or cross-validated data when possible. Report the fitted model, feature set, metric, and uncertainty or variability of inspection results.

Interpretability caveat: correlated features can distort feature importance and effect plots. Under severe multicollinearity, feature importance should not be used to claim stable mechanistic or causal effects.
