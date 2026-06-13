# R conformalInference Documentation

Source type: official package documentation.

Use in AutoStats-Agent: supports R-side conformal prediction recommendations.

Key curated points:

- conformalInference provides R tooling for conformal prediction workflows.
- Split conformal and related approaches require calibration data or resampling designs that are not used as ordinary training rows.
- Coverage statements should specify assumptions and whether they are marginal or stronger method-specific claims.
- Implementation details such as alpha, score function, and split design should be recorded.
- Basic conformal workflows should not be described as conditional-coverage guarantees.

AutoStats rule support: include R conformal tooling in software recommendations with calibration and coverage caveats.
