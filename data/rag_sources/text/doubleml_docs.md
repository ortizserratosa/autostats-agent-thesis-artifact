# DoubleML Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports future double machine learning causal workflows.

Key curated points:

- Double machine learning uses orthogonal scores and sample splitting to estimate causal parameters with flexible nuisance models.
- Workflows require clear treatment, outcome, covariates, and identification assumptions.
- Cross-fitting separates nuisance estimation from score evaluation.
- The method does not remove the need for causal design, overlap checks, and sensitivity analysis.
- Results should report estimand, nuisance learners, folds, and assumptions.

AutoStats rule support: do not permit DoubleML recommendations until causal fields and identification assumptions are explicit.
