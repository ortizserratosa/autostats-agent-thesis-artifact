# EconML Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports future heterogeneous treatment-effect workflows.

Key curated points:

- EconML focuses on causal machine learning estimators for treatment effects and heterogeneity.
- Workflows require treatment, outcome, features, and assumptions that justify causal interpretation.
- Orthogonal and doubly robust approaches can reduce sensitivity to nuisance model errors under appropriate assumptions.
- Estimator output should be interpreted as causal only when identification conditions are credible.
- Validation needs overlap, nuisance-model checks, and sensitivity caveats.

AutoStats rule support: admissible only after causal objective fields are supplied and Validator causal gates pass.
