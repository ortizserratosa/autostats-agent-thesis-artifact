# scikit-learn Probability Calibration Documentation - Curated Local Notes

Source ID: `sklearn_calibration_docs`
Source URL: https://scikit-learn.org/stable/modules/calibration.html
Evidence status: ingested_text

Probability calibration is required when predicted probabilities are interpreted as risks or are used in threshold-based decisions. A classifier may have strong ranking performance while still producing poorly calibrated probabilities.

Implementation rule: evaluate calibration with calibration curves, Brier score, log loss, and held-out validation. Use split-aware calibration methods such as `CalibratedClassifierCV` when appropriate. Do not rely on accuracy alone for imbalanced classification or risk prediction.

Calibration caveat: calibration can be invalid if the calibration data are reused for tuning in a way that leaks information. The final report must distinguish discrimination metrics such as ROC AUC from probability-quality metrics such as Brier score and calibration slope/intercept.
