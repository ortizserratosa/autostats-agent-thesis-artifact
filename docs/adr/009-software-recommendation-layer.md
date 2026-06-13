# ADR-009: Software Recommendation Layer

## Status

Accepted

## Context

AutoStats-Agent should recommend both statistically admissible methods and practical implementation workflows. Applied statistics and ML workflows differ across Python and R ecosystems, and some domains have more mature tooling in one ecosystem than the other.

## Alternatives Considered

### Option A: Model-Only Recommendations

Pros:

- Focuses on statistical methodology.
- Avoids ecosystem debates.
- Simpler output schema.

Cons:

- Leaves users without implementation guidance.
- Does not address software-specific diagnostics or APIs.
- Weakens the thesis angle about tool-using agents.

### Option B: Python-Only Software Recommendations

Pros:

- Aligns with the current codebase.
- Strong ecosystem for scikit-learn, statsmodels, PyMC, MAPIE, and ML tooling.
- Easier to test in the MVP environment.

Cons:

- Misses mature R workflows for GAMs, survival analysis, robust inference, and causal preprocessing.
- Less useful for applied statistics audiences.
- Can overfit recommendations to the implementation language.

### Option C: R-Only Software Recommendations

Pros:

- Strong statistical ecosystem for `glmnet`, `mgcv`, `survival`, `rms`, `brms`, and causal packages.
- Good fit for classical statistics workflows.
- Useful for thesis discussion of ecosystem maturity.

Cons:

- Does not align with the Python MVP implementation.
- Harder to integrate with the current execution sandbox.
- Less direct support for Python ML workflows.

### Option D: Python + R Ecosystem Recommendation

Pros:

- Recommends method and implementation path.
- Allows ecosystem-specific caveats.
- Better supports objective-dependent workflows.
- Makes tool recommendation an explicit agent responsibility.

Cons:

- Requires more source registry coverage.
- Must avoid unsupported package claims.
- Needs ongoing maintenance as APIs change.

## Decision

Recommend both the statistical method and Python/R implementation workflow. Ground recommendations in source IDs and objective classification.

## Rationale

This design reflects real applied modeling practice. For example, regularized prediction may use scikit-learn RidgeCV or R `glmnet`; heteroscedastic inference may use statsmodels HC3 or R `sandwich`/`lmtest`/`fixest`; survival analysis may use lifelines/scikit-survival or R `survival`/`rms`; conformal prediction may use MAPIE or R `conformalInference`; Bayesian workflows may use PyMC/ArviZ or Stan/brms/rstanarm.

## Consequences

The system can produce more actionable recommendations and can explain when one ecosystem is more mature for a task. The limitation is that recommendations must be kept source-grounded and updated as package documentation evolves.

## Relation to RAG + Agents Thesis

The Software Recommender operationalizes tool-aware intelligent agents. It shows how retrieved evidence and objective classification can drive not just model selection but concrete tool/API recommendations.

## Validation or Evidence

- `src/autostats_agent/agents/software_recommender.py`
- `tests/test_software_recommender.py`
- Registry source IDs include `sklearn_ridge_docs`, `r_glmnet_docs`, `statsmodels_regression_diagnostics`, `r_sandwich_docs`, `lifelines_docs`, `r_survival_docs`, `mapie_docs`, and `r_conformal_inference_docs`.
- `scripts/demo_objective_classifier.py`.
