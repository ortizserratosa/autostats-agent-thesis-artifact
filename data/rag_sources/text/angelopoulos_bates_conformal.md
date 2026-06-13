# Angelopoulos and Bates Conformal Prediction Tutorial - Curated Local Notes

Source ID: `angelopoulos_bates_conformal`
Source URL: https://arxiv.org/abs/2107.07511
Evidence status: ingested_text

Conformal prediction provides distribution-free uncertainty sets under assumptions such as exchangeability. Split conformal prediction uses a proper training set to fit the model and a separate calibration set to estimate a residual or conformity-score quantile.

Implementation rule: keep calibration data separate from model fitting and hyperparameter tuning. Report target coverage, empirical coverage on test data, interval width, calibration set size, and the exchangeability assumption.

Caveat: ordinary split conformal prediction provides marginal coverage, not guaranteed conditional coverage for every subgroup or individual point. Do not claim conditional coverage unless a method specifically supports and validates that stronger claim.
