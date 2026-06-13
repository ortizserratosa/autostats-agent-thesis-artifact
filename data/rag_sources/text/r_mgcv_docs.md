# mgcv Documentation - Curated Local Notes

Source ID: `r_mgcv_docs`
Source URL: https://cran.r-project.org/package=mgcv
Evidence status: ingested_text

The R `mgcv` package is a mature reference implementation for generalized additive models. GAMs can model nonlinear smooth relationships while preserving more interpretability than many black-box models.

Implementation rule: use GAMs when diagnostics or domain knowledge suggest nonlinear structure. Report smooth terms, basis choices or smoothing selection method, validation metrics, and any residual diagnostics.

Caveat: a GAM is not automatically causal or mechanistic. Smooth effects are model-based associations and can be distorted by omitted variables, correlated predictors, extrapolation, or poor smoothing choices.
