# ArviZ Documentation - Curated Local Notes

Source ID: `arviz_docs`
Source URL: https://python.arviz.org/
Evidence status: ingested_text

ArviZ provides diagnostics and visualization support for Bayesian workflows, including posterior summaries, convergence diagnostics, and posterior predictive checks.

Implementation rule: Bayesian reports should include priors, posterior diagnostics, posterior predictive checks, and convergence information where relevant. Posterior intervals should be described as conditional on the model, data, priors, and computation.

Caveat: Bayesian posterior predictive intervals are not the same as conformal prediction intervals. They rely on model assumptions and priors rather than distribution-free exchangeability guarantees.
