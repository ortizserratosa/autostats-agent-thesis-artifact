# Real Dataset Case Studies

Generated at: `2026-05-22T10:13:12`.
Rows completed: `4` / `4`.
Default Ollama model: `gemma3:12b`.
Default advisor model: `deepseek-r1:32b`.
Default writer model: `gemma3:12b`.
Anthropic available: `False`.
Provider timeout seconds: `None`.

## Dataset Summaries

### california_housing

- Source: scikit-learn fetch_california_housing, originally obtained from StatLib and derived from the 1990 U.S. census.
- Source URL: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
- License / usage note: Public benchmark distributed through scikit-learn. The upstream dataset description does not state a separate dataset license; use here is limited to academic benchmarking with source attribution.
- Target: `med_house_value_100k`
- Rows / columns: `20640` / `9`
- Why useful: A clean real-world tabular regression benchmark with numeric census-block features and a continuous housing-value target.

### bike_sharing_day

- Source: UCI Machine Learning Repository Bike Sharing dataset, daily file.
- Source URL: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- License / usage note: Creative Commons Attribution 4.0 International (CC BY 4.0), as stated by UCI.
- Target: `total_rentals`
- Rows / columns: `731` / `13`
- Why useful: A compact real-world demand regression case with weather and calendar predictors, no missing values, and clear licensing.

## Configuration Table

| Dataset | Config | Provider | Backend | Provider status | Answer | Repair | Latency |
|---|---|---|---|---|---|---:|---:|
| california_housing | A_chroma_ollama | ollama | jsonl_lexical | provider_success | llm_validated | False | 319.695 |
| california_housing | C_jsonl_ollama | ollama | jsonl_lexical | provider_success | llm_validated | True | 358.182 |
| bike_sharing_day | A_chroma_ollama | ollama | jsonl_lexical | provider_success | llm_validated | True | 281.132 |
| bike_sharing_day | C_jsonl_ollama | ollama | jsonl_lexical | provider_success | llm_validated | True | 290.051 |

## Predictive Results

| Dataset | Config | Executor | Advisor family | RMSE | R2 | Coverage | Width | Warnings |
|---|---|---|---|---:|---:|---:|---:|---|
| california_housing | A_chroma_ollama | hist_gradient_boosting | hist_gradient_boosting | 0.476 | 0.827 | 0.896 | 1.433 | Prediction metrics can still be compared, but classical OLS inference is not defensible.; Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only. |
| california_housing | C_jsonl_ollama | hist_gradient_boosting | hist_gradient_boosting | 0.476 | 0.827 | 0.896 | 1.433 | Prediction metrics can still be compared, but classical OLS inference is not defensible.; Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only. |
| bike_sharing_day | A_chroma_ollama | hist_gradient_boosting | hist_gradient_boosting | 638.826 | 0.898 | 0.891 | 1893.964 | Prediction metrics can still be compared, but classical OLS inference is not defensible.; Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only. |
| bike_sharing_day | C_jsonl_ollama | hist_gradient_boosting | hist_gradient_boosting | 638.826 | 0.898 | 0.891 | 1893.964 | Prediction metrics can still be compared, but classical OLS inference is not defensible.; Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only. |

## Provider Comparison

`ollama`: provider_success=4.

## Retrieval Backend Comparison

`jsonl_lexical`: direct=2, fallback=2.

## Qualitative Answer Review

- `california_housing` / `A_chroma_ollama`: Validated answer produced; interpret predictive metrics with the recorded diagnostics and caveats.
- `california_housing` / `C_jsonl_ollama`: Validated answer produced; interpret predictive metrics with the recorded diagnostics and caveats.
- `bike_sharing_day` / `A_chroma_ollama`: Validated answer produced; interpret predictive metrics with the recorded diagnostics and caveats.
- `bike_sharing_day` / `C_jsonl_ollama`: Validated answer produced; interpret predictive metrics with the recorded diagnostics and caveats.

## Limitations

- The real datasets improve external validity but do not make the benchmark exhaustive.
- Bike Sharing is treated as random-split regression, not as a forecasting benchmark.
- California Housing contains a capped target and spatial structure that the MVP handles only as ordinary numeric predictors.
- Provider failures are reported as provider/runtime outcomes, not as executor failures.

## Thesis Implications

- These case studies test whether the same Validator-gated workflow remains usable outside synthetic fixtures.
- Chroma remains the product retrieval path; JSONL remains a fallback/control comparison.
- The advisor-vs-executor distinction should be discussed whenever the deterministic executor selects a nonlinear model but ModelAdvisor remains conservative.
