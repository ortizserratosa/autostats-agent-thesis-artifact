# Demo Datasets

These datasets are deterministic synthetic fixtures for end-to-end AutoStats-Agent evaluation. They are not real personal or business records; each file is designed to exercise a specific workflow behavior while using realistic column names and target variables.

| File | Task type | Target | Designed behavior |
|---|---|---|---|
| `clean_energy_regression.csv` | Tabular regression | `monthly_energy_kwh` | Mostly linear signal where OLS, Ridge, and ElasticNet should be plausible. Useful for checking diagnostics, model comparison, and conformal interval reporting. |
| `nonlinear_claims_regression.csv` | Tabular regression | `annual_claim_cost` | Nonlinear risk surface with interactions. Useful for checking whether RandomForest and HistGradientBoosting are presented as serious challengers and whether interpretability caveats are clear. |
| `messy_education_regression.csv` | Tabular regression | `final_exam_score` | Mixed numeric/categorical dataset with missing values, ID-like and time-like columns, and high-cardinality `school_name`. Useful for schema inspection, preprocessing warnings, and R/Python workflow clarity. |

Regenerate the files with:

```bash
.venv/bin/python scripts/generate_demo_datasets.py
```
