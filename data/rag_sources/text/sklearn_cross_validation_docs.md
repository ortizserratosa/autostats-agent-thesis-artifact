# scikit-learn Cross-Validation Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports split-aware validation, cross-validation diagnostics, and leakage-aware model assessment.

Key curated points:

- Cross-validation estimates generalization performance by repeatedly fitting on training folds and evaluating held-out folds.
- Test data should remain untouched until final evaluation; using it during model choice biases reported performance.
- Preprocessing, feature selection, imputation, and scaling must be fit inside the training fold, usually through a Pipeline.
- Time-ordered, grouped, and stratified data require splitters that respect the data-generating structure.
- Cross-validation results should be reported with uncertainty, such as fold mean and spread, not as a single magical truth.

AutoStats rule support: require split-aware preprocessing, leakage scans, and honest separation between validation and final test metrics.
