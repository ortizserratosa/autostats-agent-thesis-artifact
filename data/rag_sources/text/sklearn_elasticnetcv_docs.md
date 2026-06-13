# scikit-learn ElasticNetCV Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports regularized linear model comparison when predictors are correlated.

Key curated points:

- ElasticNetCV tunes both L1/L2 mixing and penalty strength by cross-validation.
- Elastic net can be more stable than pure lasso when correlated features should be handled as groups.
- The l1_ratio grid and selected alpha should be recorded as part of the reproducibility trail.
- As with other regularized linear models, scaling and split-aware preprocessing are expected.
- Feature selection from elastic net is not a causal or mechanistic proof.

AutoStats rule support: include ElasticNetCV in the next model-comparison roadmap and report coefficient caveats.
