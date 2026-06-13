# Model Documentation Coverage

Registered sources: 268
Full-text sources: 125
Summary-note sources: 19
Metadata-only sources: 123
Policy-blocked sources: 65

## Tier 1 Coverage

Covered families: 9 / 9
Text-grounded families: 9 / 9
Substantial families: 9 / 9

- `linear_models_classical_inference`: covered, text, sources=11, ecosystems=python, r
- `regularized_linear_models`: covered, text, sources=6, ecosystems=python, r
- `tree_based_ensembles`: covered, text, sources=13, ecosystems=general, python, r
- `conformal_prediction_uncertainty`: covered, text, sources=7, ecosystems=general, python, r
- `interpretability_explainable_ml`: covered, text, sources=10, ecosystems=general, python, r
- `survival_analysis`: covered, text, sources=7, ecosystems=python, r
- `causal_inference`: covered, text, sources=14, ecosystems=general, python, python_r, r
- `bayesian_modeling`: covered, text, sources=6, ecosystems=python, r, stan
- `time_series_forecasting`: covered, text, sources=8, ecosystems=general, python, python_r, r

## Tier 2 Coverage

Registered families: 27 / 27
Text-grounded families: 25 / 27

- `svm_svr`: registered, text, sources=1
- `knn`: registered, text, sources=1
- `naive_bayes`: registered, text, sources=1
- `lda_qda`: registered, text, sources=1
- `quantile_regression`: registered, text, sources=2
- `robust_regression`: registered, text, sources=5
- `mixed_effects_models`: registered, text, sources=4
- `panel_fixed_effects`: registered, text, sources=2
- `loess`: registered, text, sources=1
- `kernel_regression`: registered, text, sources=2
- `splines`: registered, text, sources=4
- `mars`: registered, text, sources=1
- `tabnet`: registered, text, sources=2
- `ft_transformer`: registered, text, sources=2
- `saint`: registered, metadata-only, sources=1
- `tabpfn`: registered, metadata-only, sources=1
- `matching`: registered, text, sources=1
- `weighting`: registered, text, sources=1
- `doubly_robust_methods`: registered, text, sources=1
- `instrumental_variables`: registered, text, sources=1
- `difference_in_differences`: registered, text, sources=1
- `regression_discontinuity`: registered, text, sources=1
- `aft_survival_models`: registered, text, sources=2
- `competing_risks`: registered, text, sources=1
- `prophet`: registered, text, sources=1
- `state_space_models`: registered, text, sources=1
- `hierarchical_forecasting`: registered, text, sources=2

## Software Coverage

Software IDs covered: 87

- `general`: 12 mapped sources
- `python`: 45 mapped sources
- `python_r`: 2 mapped sources
- `r`: 35 mapped sources
- `stan`: 1 mapped sources

## Limitations

- Coverage artifacts do not make AutoStats-Agent a full AutoML system.
- Tier 2 families are registered for cautious/future recommendations, not strong default recommendations.
- Copyrighted books remain metadata-only unless lawful open text or user-provided excerpts are available.
- Passage-level grounding depends on the latest ingestion build report.

Next recommended milestone: Citation-faithfulness evaluation and executable non-regression demos
