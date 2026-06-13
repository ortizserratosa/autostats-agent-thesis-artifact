# Conformalized Quantile Regression - Curated Local Notes

Source ID: `cqr`
Source URL: https://arxiv.org/abs/1905.03222
Evidence status: ingested_text

Conformalized quantile regression combines quantile regression with conformal calibration to produce adaptive prediction intervals. The method is useful when uncertainty varies across the feature space.

Implementation rule: train lower and upper quantile models on training data, calibrate interval residuals on a separate calibration set, and evaluate empirical coverage on untouched test data.

Caveat: conformalized quantile regression is more adaptive than constant-width split conformal intervals, but it still requires valid calibration design and assumptions such as exchangeability.
