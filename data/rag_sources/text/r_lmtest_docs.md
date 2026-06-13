# lmtest Documentation - Curated Local Notes

Source ID: `r_lmtest_docs`
Source URL: https://cran.r-project.org/package=lmtest
Evidence status: ingested_text

The R `lmtest` package supports diagnostic tests and hypothesis tests for linear model workflows. It is often combined with robust covariance estimators from `sandwich`.

Implementation rule: use diagnostic tests as part of a broader regression validation workflow, not as the only evidence for model adequacy. When heteroscedasticity is detected, classical standard errors should be replaced or supplemented with robust covariance estimates.

Caveat: passing a single diagnostic test does not prove all model assumptions. Report residual plots, influence diagnostics, and collinearity diagnostics alongside formal tests where relevant.
