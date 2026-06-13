# Thesis Results Plan

This plan maps the current AutoStats-Agent implementation to thesis-ready experiments and qualitative evidence.

## Research Questions

1. Can a RAG-backed multi-agent workflow produce more traceable modeling recommendations than an unconstrained LLM answer?
2. Does explicit validation reduce unsafe statistical claims such as causal overclaiming, unstable OLS interpretation, or unsupported conformal guarantees?
3. How do retrieval backends and LLM providers affect recommendation grounding, answer quality, latency, and failure behavior?
4. Can structured artifacts make a local AI assistant reproducible enough for technical decision support in tabular modeling?
5. Can a local advisor model interpret rich user intent without taking control of deterministic empirical model selection?

## Experimental Matrix

The current audit matrix uses three synthetic but realistic regression datasets:

- clean mostly-linear energy regression;
- nonlinear insurance claims regression;
- messy education regression with missingness, IDs, dates, and high-cardinality categorical variables.

The provider/backend configurations are:

- Chroma + Ollama as the recommended product path;
- Chroma + Anthropic as hosted provider comparison when credentials exist;
- JSONL + Ollama as fallback/control;
- JSONL + Anthropic as optional fallback/control, recorded unavailable when credentials are missing.

The real-dataset case-study matrix uses:

- California Housing from scikit-learn, target `med_house_value_100k`;
- UCI Bike Sharing daily demand, target `total_rentals`.

The same four provider/backend configurations are used where providers are available. Chroma remains the product path; JSONL remains fallback/control. Anthropic failures, timeouts, or key-missing states must be reported as provider/runtime outcomes without discarding executor metrics.

## Metrics To Report

- Executor model selected and ModelAdvisor primary family.
- UserIntentProfile fields: priorities, software preference, audience, risk tolerance, requested outputs, negative preferences, ambiguities, and extraction method.
- RecommendationDecision fields: executor-selected model, advisor-recommended model, trade-offs, decision method, and evidence IDs used for recommendation claims.
- Test RMSE and R2 for the selected executor model.
- Target coverage, empirical conformal coverage, and average interval width.
- Retrieval backend requested/used, fallback flag, and fallback reason.
- Advisor provider/model requested/used, writer provider/model requested/used, final answer source, validation status, repair attempts, token usage when available, and latency.
- Validator warnings and blocked claims.
- Artifact paths for reproducibility.
- Dataset source and license/usage notes for real case studies.
- Citation-faithfulness status: missing evidence IDs, metric mismatches, caveat failures, unsupported claims, and provider/backend transparency.
- Natural-language intent check status and local advisor model comparison status.

## Thesis Tables And Figures

- Dataset summary table with target, row/column counts, schema issues, and intended stress test.
- Provider/backend matrix table from `reports/end_to_end_workflow_matrix.md`.
- Real-dataset case-study table from `reports/real_dataset_case_studies.md`.
- Citation-faithfulness summary table from `reports/citation_faithfulness_report.md`.
- Natural-language intent check table from `reports/natural_language_intent_checks.md`.
- Local advisor model comparison table from `reports/local_advisor_model_comparison.md`.
- Retrieval fallback and provider availability table.
- Model-selection table comparing selected executor model against ModelAdvisor family.
- Final-answer quality table covering directness, grounding, software clarity, interval explanation, and raw-code hiding.
- Workflow architecture diagram from `docs/workflow_architecture.md`.

## Qualitative Examples

Use short excerpts from final answers and quality review artifacts to compare:

- a validated Ollama answer;
- a hosted-provider Anthropic answer or a correctly classified provider failure;
- Chroma versus JSONL evidence metadata;
- R-preferred wording on the messy education dataset;
- validator warnings for high-cardinality categoricals, heteroscedasticity, or unstable coefficient interpretation.
- a citation-faithfulness warning or failure, if any, showing how the deterministic audit informs thesis limitations.
- a case where the executor winner and advisor recommendation differ, explaining why this is a trade-off rather than a hidden LLM override.

## Ablations

- Disable Chroma by forcing JSONL and compare evidence/source diversity.
- Force provider unavailability and show the safe failure path.
- Use deterministic mode only in tests to show why it is not considered the product answer path.
- Rerun with and without conformal objective wording to show how interval requirements enter diagnostics and final prose.
- Compare heuristic/current advisor behavior with `deepseek-r1:32b` while keeping `gemma3:12b` as writer.

## Limitations

- The executable workflow is regression-only.
- The candidate model set is bounded and not a full AutoML search.
- Conformal intervals are marginal and split-based; no conditional coverage claim is supported.
- RAG coverage is strong for core model/software documentation but still mixed across the whole registry.
- Hosted provider comparisons require credentials and should not be fabricated.
- Synthetic fixtures are useful for reproducibility but should be supplemented with lawful real datasets before final thesis claims.
- California Housing has a capped target and spatial structure that the MVP treats as ordinary numeric predictors.
- Bike Sharing is evaluated as random-split regression rather than time-series forecasting.
- Deterministic citation-faithfulness checks are heuristic and should be paired with human review before final submission.
- Intent extraction is structured and validated, but it is still an inference from user wording and may require clarification for ambiguous requests.

## Final Experiments Before Writing

- Run `scripts/run_natural_language_intent_checks.py` on California Housing and Bike Sharing.
- Run `scripts/run_local_advisor_model_comparison.py` to compare heuristic/current advisor behavior with `deepseek-r1:32b`.
- Rerun citation-faithfulness after the advisor/writer artifacts are regenerated.
- Freeze feature development after these reports are produced and move to final thesis writing/editing.
