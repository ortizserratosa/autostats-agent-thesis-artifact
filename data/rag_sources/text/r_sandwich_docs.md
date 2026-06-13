# sandwich Documentation - Curated Local Notes

Source ID: `r_sandwich_docs`
Source URL: https://sandwich.r-forge.r-project.org/
Evidence status: ingested_text

The R `sandwich` package provides robust covariance matrix estimators, including heteroscedasticity-consistent covariance estimators used with linear and generalized linear model workflows.

Implementation rule: when heteroscedasticity is detected and coefficient inference is still required, use a robust covariance estimator and report the covariance type. Pairing robust covariance with hypothesis-test tools such as `lmtest` is a common R workflow.

Caveat: robust standard errors adjust uncertainty estimates under heteroscedasticity; they do not fix misspecification, omitted variables, endogeneity, multicollinearity, or influential observations.
