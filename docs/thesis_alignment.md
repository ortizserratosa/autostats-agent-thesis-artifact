# Thesis Alignment

## Supervisor Topic

The thesis topic is the integration of Retrieval-Augmented Generation (RAG) and intelligent agents in artificial intelligence applications. The technical focus is how RAG can mitigate LLM limitations such as hallucination, lack of external knowledge, and weak access to domain-specific or up-to-date information, while intelligent agents coordinate planning, tool use, decision-making, critique, and reporting.

## Research Interpretation

AutoStats-Agent interprets the topic as a reliability problem: an AI system should not merely generate plausible modeling advice. It should retrieve external evidence, classify the user's objective, run deterministic diagnostics, coordinate specialized agents, validate claims, and only then produce a recommendation with documented limitations.

The core research question becomes:

> Can a RAG-backed multi-agent workflow produce more traceable and statistically defensible modeling recommendations than an unconstrained LLM or a model-only AutoML script?

## Why AutoStats-Agent Is a Suitable Domain

Statistical modeling is a strong domain for studying RAG and agents because it contains many failure modes that generic LLMs can mishandle:

- confusing prediction with causal inference;
- interpreting unstable coefficients under multicollinearity;
- reporting classical p-values under heteroscedasticity;
- ignoring leakage;
- recommending complex models without validation evidence;
- treating censored survival outcomes as ordinary regression targets;
- claiming uncertainty guarantees without calibration or assumptions.

These failures are concrete, measurable, and well documented in statistical methodology. That makes the project suitable for technical evaluation rather than only subjective demonstration.

## RAG Component

The evidence layer currently consists of:

- a schema-v3 source registry with 268 sources;
- explicit ingestion statuses such as `metadata_only`, `official_docs_pending_ingestion`, `open_access_pending_ingestion`, and `ingested_text`;
- 126 full-text sources, 18 summary-note sources, and 123 metadata-only sources in the latest verified ingestion report;
- a deterministic JSONL lexical fallback index with 2345 chunks;
- an optional ChromaDB dense retrieval backend and benchmark harness, with Chroma available in the latest verified environment and used as the default requested runtime backend;
- a lawful source-ingestion policy that blocks pirated or unauthorized copyrighted material;
- a declarative model/software documentation map at `data/model_knowledge/source_to_model_family_map.yaml`;
- model-documentation coverage artifacts showing 9/9 Tier 1 families covered with text-grounded substantial evidence and 27/27 Tier 2 families registered;
- retrieval-faithfulness tests for multicollinearity, heteroscedasticity, leakage prevention, conformal prediction, survival analysis, and LLM report grounding;
- model/software documentation retrieval tests for regularized regression, nonlinear tabular prediction, robust inference, logistic regression, survival, causal, Bayesian, time-series, conformal, interpretability, panel fixed effects, and mixed effects queries;
- retrieval-backend tests and benchmark artifacts reporting Recall@k, MRR, expected-source hit rate, latency, chunk counts, and backend availability.
- runtime ModelAdvisor reports that preserve retrieval-backend metadata, evidence source IDs, provenance-aware evidence status, and Chroma-to-JSONL fallback details.

The system deliberately does not claim full passage-grounded RAG while many sources remain metadata-only or pending ingestion. This distinction is thesis-relevant because it separates source-aware retrieval from passage-grounded retrieval.

## Intelligent Agent Component

AutoStats-Agent uses explicit agent roles:

- Objective Classifier: determines whether the task is prediction, inference, causal inference, survival analysis, conformal prediction, or another objective.
- Intake Agent: converts natural-language requests and optional config into a runtime `WorkflowSpec`.
- Librarian: retrieves evidence and maps it to decision rules.
- Executor: runs deterministic analysis and writes artifacts.
- Validator: blocks unsupported or statistically unsafe claims.
- Software Recommender: maps objectives and diagnostics to Python/R tools.
- ModelAdvisor: converts objective, diagnostics, evidence provenance, and model-family documentation into a structured recommendation or clarification block.
- Scientific Writer: drafts deterministic or LLM-assisted reports, runs a bounded Validator-guided repair loop for product answers, but cannot approve recommendations.

The current implementation uses a modular local control loop as the deterministic baseline and includes a constrained LangGraph prototype for comparison when the optional dependency is installed. Runtime execution is driven by `WorkflowSpec`; ADRs support thesis writing but are not workflow components.

## Tool Use and External Execution

The system uses tools and code execution in several ways:

- `scripts/demo_synthetic.py` runs an end-to-end statistical demo.
- `scripts/inspect_sources.py` audits source registry status.
- `scripts/inspect_sources.py --policy-check` summarizes lawful ingestion policy decisions.
- `scripts/ingest_open_sources.py` builds or dry-runs the curated ingestion plan.
- `scripts/inspect_model_documentation_coverage.py` audits Tier 1 / Tier 2 source and software coverage and writes JSON/Markdown reports.
- `scripts/demo_intake_agent.py` writes an intake `WorkflowSpec` and clarification questions.
- `scripts/demo_user_workflow.py` starts from a natural-language request and writes user-workflow artifacts.
- `src/autostats_agent/api/server.py` provides a FastAPI interface over the same workflow, and `frontend/` provides the React/Vite chat frontend, with structured artifacts plus answer, retrieval, and execution metadata exposed in a details panel rather than the main answer.
- `scripts/generate_frontend_demo_dataset.py` creates the frontend regression fixture.
- `scripts/demo_langgraph_workflow.py` exercises the optional constrained LangGraph prototype or writes an unavailable-state artifact.
- `scripts/build_chroma_index.py` builds the optional ChromaDB index or records dependency unavailability.
- `scripts/demo_retrieval_backends.py` compares retrieval backends and writes benchmark artifacts.
- `scripts/demo_objective_classifier.py` demonstrates objective classification and software recommendations.
- `scripts/demo_objective_workflow.py` creates objective-dependent recommendation artifacts.
- `scripts/demo_conformal_prediction.py` creates split conformal prediction intervals and Validator artifacts.
- `scripts/demo_llm_assisted.py` optionally calls LLM providers and records provider/model-specific metadata, while falling back deterministically when providers are unavailable.
- `scripts/demo_llm_provider_comparison.py` records provider availability, model use, fallback state, and Validator review metadata.

The Executor uses Python statistical libraries through a controlled local workflow rather than arbitrary shell execution. This supports reproducibility and safety.

## Hallucination Mitigation

AutoStats-Agent mitigates hallucination through layered constraints:

- evidence retrieval is separated from report generation;
- source ingestion status is explicit;
- source-ingestion policy blocks unauthorized copyrighted text and keeps unclear sources metadata-only;
- metadata-only sources cannot be described as passage-grounded evidence;
- the local app defaults to Ollama `gemma3:12b`, but final user-facing wording is published only after Validator approval; if the provider is unavailable or all repair attempts fail, the product returns a plain-language failure or clarification message instead of deterministic recommendation prose;
- LLMs can draft or critique but cannot approve final recommendations;
- `WorkflowSpec` prevents execution when critical intake fields are missing;
- ModelAdvisor cannot emit executable survival, causal, or time-series recommendations until required design fields are available;
- the Validator blocks unsupported claims, false approval claims, unjustified causal language, and unsupported conformal coverage claims;
- conformal reports must state calibration design, empirical coverage, and exchangeability before approval;
- reports include retrieved source IDs, retrieval-backend metadata, LLM metadata, and repair-attempt metadata when applicable;
- API and frontend execution payloads surface predictive metrics only when the deterministic regression executor actually ran.

This design directly addresses the thesis theme that RAG can reduce hallucination by grounding generation in external knowledge, while agents can enforce workflow and validation constraints.

## Reliability and Evaluation

The current reliability strategy includes:

- compile checks;
- unit tests;
- source-registry validation;
- retrieval-faithfulness tests;
- retrieval-backend benchmark tests;
- source-policy tests;
- model-documentation retrieval tests;
- intake-agent tests;
- objective-classifier tests;
- software-recommender tests;
- synthetic workflow tests;
- conformal artifact tests;
- Validator blocking tests;
- ModelAdvisor tests;
- RecommendationReport tests;
- Scientific Writer grounding tests;
- LLM repair-loop tests;
- frontend import smoke tests;
- frontend handler and Ollama-default regression tests;
- FastAPI recommend-endpoint tests;
- API execution-semantics tests;
- frontend production build tests;
- frontend metric-display tests;
- LLM metadata tests;
- deterministic demo artifacts;
- user-workflow artifacts;
- model-documentation coverage artifacts.

The current suite should be rerun after every milestone. Future evaluation should add citation-faithfulness scoring, survival-analysis demos, calibrated-classification checks, tuned model-comparison uncertainty, richer ModelAdvisor report evaluation, and LLM output quality audits.

## Technical Decisions as Thesis Evidence

The ADR set under `docs/adr/` documents the major technical decisions:

- system architecture;
- RAG source policy;
- retrieval backend;
- chunking and ingestion;
- agent orchestration;
- LLM provider strategy;
- Validator design;
- evaluation strategy;
- software recommendation layer;
- demo design and Ridge recommendation;
- conformal prediction workflow;
- intake agent and workflow specification;
- source discovery and copyright policy.
- model and software documentation corpus.
- final MVP app and ModelAdvisor.

These ADRs compare alternatives and justify trade-offs, making them directly reusable in thesis chapters.

## Current Limitations

- 123 sources are still metadata-only and 65 are policy-blocked.
- The ModelAdvisor is integrated as a recommendation layer, but it does not replace executable statistical workflows.
- Tier 2 SAINT and TabPFN remain registered but metadata-only and should be treated as future-work/cautious recommendation families.
- Dense retrieval with ChromaDB has benchmark scaffolding and was available in the latest verified venv; it is the default requested backend, but JSONL lexical retrieval remains the required hidden fallback.
- LangGraph has a constrained prototype, but `langgraph` is not installed in the current venv.
- LLM provider availability is environment-dependent; provider-unavailable shells, repair-loop validation failures, and Gemini transient-fallback behavior are tested. Deterministic writing remains available for tests and structured artifact generation, not as the successful product answer path.
- The React/FastAPI frontend is local-first, chat-style, and not designed as a hosted multi-user application.
- The synthetic demo does not yet include survival analysis, calibrated classification, or causal-inference workflows.
- The system is a research prototype, not a production AutoML platform.

## Planned Extensions

Planned thesis-supporting extensions include:

- adding retrieval-faithfulness and citation-faithfulness benchmarks;
- evaluating ChromaDB dense retrieval and hybrid retrieval with the dependency installed;
- expanding the LangGraph comparison prototype;
- adding survival-analysis and causal-inference demos;
- adding calibrated classification and richer interval methods;
- adding tuned nonlinear/GBDT model comparison with conformal wrappers;
- evaluating LLM-assisted report drafts against deterministic Validator rules.
