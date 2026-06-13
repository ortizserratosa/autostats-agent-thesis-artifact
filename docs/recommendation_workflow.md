# Recommendation Workflow

AutoStats-Agent uses LLM-assisted intent interpretation with deterministic execution and evidence-grounded recommendation. It does not let an LLM freely choose the empirical winner.

## Current Flow

1. `IntakeAgent` creates `WorkflowSpec` from the natural-language request and explicit dataset inputs.
2. `UserIntentAgent` creates `UserIntentProfile`, a rich preference profile with graded priorities, software preference, uncertainty needs, audience, risk tolerance, requested outputs, constraints, negative preferences, ambiguities, and a free-text summary.
3. Intent extraction is preference-only. If the advisor model returns a concrete model field such as `recommended_model`, the payload is rejected and the deterministic heuristic fallback is recorded.
4. Retrieval is planned from the request, `WorkflowSpec`, and `UserIntentProfile`; after execution, retrieval is refreshed with the executor winner, available baselines, diagnostics, and conformal interval needs.
5. The deterministic executor selects the empirical winner among implemented candidates using held-out metrics.
6. `RecommendationDecision` combines the full intent profile, executor leaderboard, diagnostics, conformal metrics, retrieved evidence IDs, software preference, and Validator constraints.
7. `ScientificWriterAgent` receives the structured decision and writes the final user-facing answer. It may explain trade-offs, but it must not change the executor metrics or invent evidence.
8. Validator review and repair run before a provider-backed final answer is presented.

## Boundaries

- Metrics come from executor artifacts, not RAG or the writer.
- Documentation evidence supports methodological and software claims, not the empirical ranking.
- `executor_selected_model` is the best tested model for the run.
- `advisor_recommended_model` may differ when interpretability, robustness, audience, software preference, or Validator constraints make a different reportable workflow more defensible.
- Compact labels such as `performance_sensitive` or `conservative` are reporting summaries only; they are not the intent representation and not the sole decision driver.

## Local Models

- Advisor reasoning model: Ollama `deepseek-r1:32b`.
- Writer model: Ollama `gemma3:12b`.
- Hosted providers remain optional writer/comparison paths and are not required for the MVP.

## Audit Artifacts

Each run can write:

- `user_intent_profile.json`
- `recommendation_decision.json`
- `model_recommendation_report.json`
- `final_natural_language_answer_metadata.json`

Evaluation reports include natural-language intent checks, local advisor comparison, and citation-faithfulness checks that verify the new advisor/writer metadata and decision fields.
