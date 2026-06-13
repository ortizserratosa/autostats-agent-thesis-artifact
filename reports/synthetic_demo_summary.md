# Synthetic Demo Summary

Final recommendation: `ridge` (approved by Validator).

## Model Comparison

| Model | Train RMSE | Test RMSE | CV RMSE | Gap |
|---|---:|---:|---:|---:|
| `leaky_linear` | 0.030 | 0.028 | 0.030 +/- 0.002 | -4.7% |
| `ols_baseline` | 2.008 | 2.263 | 2.009 +/- 0.367 | 11.3% |
| `ols_hc3` | 2.008 | 2.263 | 2.009 +/- 0.367 | 11.3% |
| `random_forest` | 0.757 | 2.229 | 1.922 +/- 0.524 | 66.0% |
| `ridge` | 2.009 | 2.258 | 2.009 +/- 0.374 | 11.0% |

## Key Diagnostics

- Max VIF: 359.77
- Condition number: 42.13
- Breusch-Pagan p-value: 0.03999
- High influence count: 13
- Leakage candidates detected and excluded: leakage_proxy

## RAG Evidence

- `applied_predictive_modeling`: Applied Predictive Modeling. https://appliedpredictivemodeling.com/
- `breusch_pagan_test`: A Simple Test for Heteroscedasticity and Random Coefficient Variation. https://doi.org/10.2307/1911963
- `brier_score`: Verification of Forecasts Expressed in Terms of Probability. https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2
- `calibration_van_calster`: Calibration: The Achilles Heel of Predictive Analytics. https://doi.org/10.1186/s41512-019-0056-7
- `companion_applied_regression`: An R Companion to Applied Regression. https://socialsciences.mcmaster.ca/jfox/Books/Companion/
- `cook_distance`: Detection of Influential Observation in Linear Regression. https://doi.org/10.2307/1268249
- `cox_life_tables`: Regression Models and Life-Tables. https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
- `dvc_docs`: DVC Documentation. https://dvc.org/doc
- `elastic_net_zou_hastie`: Regularization and Variable Selection via the Elastic Net. https://doi.org/10.1111/j.1467-9868.2005.00503.x
- `esl`: The Elements of Statistical Learning. https://hastie.su.domains/ElemStatLearn/
- `gam_hastie_tibshirani`: Generalized Additive Models. https://doi.org/10.1201/9780203753781
- `gbdt_vs_dl_tabular`: Why Do Tree-Based Models Still Outperform Deep Learning on Tabular Data?. https://arxiv.org/abs/2207.08815

The recommendation relies on RAG rules for multicollinearity/regularization, heteroscedasticity, influence diagnostics, leakage prevention, and tabular model hierarchy.

Ridge is recommended as a conservative Validator-approved model under severe multicollinearity and after leakage exclusion. It does not strongly dominate OLS predictively; the improvement in test RMSE is marginal. The recommendation is based on methodological admissibility, coefficient stability concerns, leakage exclusion, and Validator approval.

## Rejected or Blocked Recommendations

- `leaky_linear`: Target-derived or suspiciously target-correlated features detected. Evidence: Detected leakage candidates: leakage_proxy. Esta recomendación queda bloqueada porque no está suficientemente respaldada por el RAG y/o no ha superado la validación crítica.
- `ols_baseline_coefficient_interpretation`: Severe multicollinearity makes individual OLS coefficient interpretation unstable. Evidence: max VIF=359.77; condition number=42.13. Esta recomendación queda bloqueada porque no está suficientemente respaldada por el RAG y/o no ha superado la validación crítica.
- `classical_ols_inference`: Heteroscedasticity invalidates classical OLS standard errors. Evidence: Breusch-Pagan p-value=0.03999. Esta recomendación queda bloqueada porque no está suficientemente respaldada por el RAG y/o no ha superado la validación crítica.
- `unqualified_ols_summary`: Influential observations are present. Evidence: 13 observations exceed the Cook's-distance screening threshold. Esta recomendación queda bloqueada porque no está suficientemente respaldada por el RAG y/o no ha superado la validación crítica.
- `random_forest`: Model is too flexible for an unqualified MVP recommendation. Evidence: Random forest generalization gap=66.02%. Esta recomendación queda bloqueada porque no está suficientemente respaldada por el RAG y/o no ha superado la validación crítica.

## Remaining Limitations

- The evidence index is metadata-only until lawful source excerpts are added.
- The synthetic dataset is designed to expose statistical failure modes; results are not a domain model.
- Ridge is a conservative recommendation under severe collinearity, but nonlinear residual structure should be revisited with tuned nonlinear models.
- Uncertainty intervals are not yet implemented in this demo.
