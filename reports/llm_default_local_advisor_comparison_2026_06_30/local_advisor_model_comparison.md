# Local Advisor Model Comparison

Generated at: `2026-06-30T18:06:56`.
Dataset: `data/real/california_housing.csv`.
Target: `med_house_value_100k`.
Writer: `ollama` / `gemma3:12b`.

| Comparison | Advisor | Intent method | Decision method | Executor | Advisor recommendation | Answer | Repair | Latency |
|---|---|---|---|---|---|---|---:|---:|
| heuristic_current | deterministic / heuristic | heuristic_fallback | heuristic_fallback | hist_gradient_boosting | regularized_linear_models | llm_validated | False | 131.589 |
| deepseek_local | ollama / deepseek-r1:32b | llm_json_recovered | llm_json_recovered | hist_gradient_boosting | regularized_linear_models | llm_failed_validation | True | 581.677 |

## Summary

{
  "decision_methods": {
    "deepseek_local": "llm_json_recovered",
    "heuristic_current": "heuristic_fallback"
  },
  "intent_methods": {
    "deepseek_local": "llm_json_recovered",
    "heuristic_current": "heuristic_fallback"
  },
  "recommendations": {
    "deepseek_local": "regularized_linear_models",
    "heuristic_current": "regularized_linear_models"
  },
  "repair_loop_rows": 1,
  "rows": 2,
  "validated_answers": 1
}