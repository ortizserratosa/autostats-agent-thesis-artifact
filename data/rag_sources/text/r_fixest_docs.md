# fixest Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports R-side econometric inference, fixed effects, and robust covariance.

Key curated points:

- fixest provides efficient estimation for linear, generalized linear, and fixed-effects models.
- Robust and clustered standard errors are important for many econometric panel workflows.
- Fixed effects absorb group-level structure but do not by themselves solve causal identification.
- Model formulas, clustering levels, and fixed-effect dimensions should be recorded.
- Panel workflows need clear unit, time, treatment, and outcome definitions.

AutoStats rule support: recommend fixest for R panel/inference workflows with explicit robust covariance and identification caveats.
