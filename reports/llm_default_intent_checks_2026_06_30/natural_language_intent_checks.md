# Natural-Language Intent Checks

Generated at: `2026-06-30T18:32:30`.
Advisor model: `deepseek-r1:32b`.
Writer model: `gemma3:12b`.
Rows matched: `6` / `8`.

| Dataset | Request | Executor | Advisor | Intent Style | Answer | Matched | Notes |
|---|---|---|---|---|---|---:|---|
| california_housing | performance_first | hist_gradient_boosting | hist_gradient_boosting | Accuracy-focused with uncertainty | llm_validated | True | Expectation matched. |
| california_housing | interpretability_first_r | hist_gradient_boosting | regularized_linear_models | interpretable-R-model-with-uncertainty | llm_validated | True | Expectation matched. |
| california_housing | balanced_conservative | hist_gradient_boosting | hist_gradient_boosting | Performance & Robustness with Interpretability | llm_validated | False | robustness_priority: expected high, observed medium |
| california_housing | conservative_statistical | hist_gradient_boosting | regularized_linear_models | conservative_defensible | llm_validated | True | Expectation matched. |
| bike_sharing_day | performance_first | hist_gradient_boosting | hist_gradient_boosting | Accuracy-focused with uncertainty | llm_validated | True | Expectation matched. |
| bike_sharing_day | interpretability_first_r | hist_gradient_boosting | regularized_linear_models | interpretable-R-model-with-uncertainty | llm_failed_validation | True | Expectation matched. |
| bike_sharing_day | balanced_conservative | hist_gradient_boosting | hist_gradient_boosting | Performance & Robustness with Interpretability | llm_validated | False | robustness_priority: expected high, observed medium |
| bike_sharing_day | conservative_statistical | hist_gradient_boosting | regularized_linear_models | conservative_defensible | llm_validated | True | Expectation matched. |