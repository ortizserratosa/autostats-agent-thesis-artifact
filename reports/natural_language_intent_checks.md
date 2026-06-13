# Natural-Language Intent Checks

Generated at: `2026-05-26T20:42:29`.
Advisor model: `deepseek-r1:32b`.
Writer model: `gemma3:12b`.
Rows matched: `8` / `8`.

| Dataset | Request | Executor | Advisor | Intent Style | Answer | Matched | Notes |
|---|---|---|---|---|---|---:|---|
| california_housing | performance_first | hist_gradient_boosting | hist_gradient_boosting | performance_explainability_tradeoff | deterministic_test_mode | True | Expectation matched. |
| california_housing | interpretability_first_r | hist_gradient_boosting | regularized_linear_models | interpretability_sensitive | deterministic_test_mode | True | Expectation matched. |
| california_housing | balanced_conservative | hist_gradient_boosting | regularized_linear_models | conservative | deterministic_test_mode | True | Expectation matched. |
| california_housing | conservative_statistical | hist_gradient_boosting | regularized_linear_models | conservative | deterministic_test_mode | True | Expectation matched. |
| bike_sharing_day | performance_first | hist_gradient_boosting | hist_gradient_boosting | performance_explainability_tradeoff | deterministic_test_mode | True | Expectation matched. |
| bike_sharing_day | interpretability_first_r | hist_gradient_boosting | regularized_linear_models | interpretability_sensitive | deterministic_test_mode | True | Expectation matched. |
| bike_sharing_day | balanced_conservative | hist_gradient_boosting | regularized_linear_models | conservative | deterministic_test_mode | True | Expectation matched. |
| bike_sharing_day | conservative_statistical | hist_gradient_boosting | regularized_linear_models | conservative | deterministic_test_mode | True | Expectation matched. |