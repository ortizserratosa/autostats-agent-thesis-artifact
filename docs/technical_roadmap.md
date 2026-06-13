# Technical Roadmap

## MVP Already Implemented

- Schema-v3 source registry with 268 registered sources.
- Explicit ingestion statuses for metadata-only, pending, and text-ingested sources.
- 126 full-text sources and 18 summary-note sources in the latest verified ingestion report, including official scikit-learn, statsmodels, MAPIE, lifelines, scikit-survival, XGBoost, LightGBM, CatBoost, R package docs, conformal references, causal docs, Bayesian docs, forecasting docs, and model-selection sources.
- JSONL lexical fallback retrieval with 2345 chunks.
- Optional ChromaDB dense retrieval backend and retrieval-backend benchmark; Chroma was available in the latest verified environment and is now the default requested runtime backend.
- Tier 1 / Tier 2 model and software documentation corpus with 9/9 Tier 1 families covered and 27/27 Tier 2 families registered.
- Declarative `data/model_knowledge/source_to_model_family_map.yaml` for ModelAdvisor integration.
- Runtime `ModelAdvisorAgent` with structured `ModelRecommendation` output.
- Rich `UserIntentProfile` extraction that records graded priorities, software preference, uncertainty needs, audience, risk tolerance, requested outputs, constraints, negative preferences, ambiguities, and a free-text summary without selecting a concrete model.
- `RecommendationDecision` layer that combines user intent, executor metrics, diagnostics, conformal interval results, retrieved evidence, software preference, and Validator constraints.
- Local advisor/writer split with `deepseek-r1:32b` as advisor model and `gemma3:12b` as writer model, with deterministic heuristic fallback.
- RecommendationReport JSON/Markdown artifacts and final natural-language answer artifacts.
- Retrieval-backend selection metadata with Chroma-to-JSONL fallback recording.
- React/Vite chat frontend in `frontend/` backed by FastAPI in `src/autostats_agent/api/server.py`, with Ollama `gemma3:12b` and Chroma defaults, a Validator-guided repair loop for final answers, explicit answer and execution metadata, and JSONL fallback behavior behind the main chat surface.
- Bounded LLM repair attempts with `final_answer_source`, `answer_validation_status`, `llm_repair_loop_used`, and `llm_attempt_count` metadata.
- Advisor/writer metadata with intent extraction method, recommendation decision method, advisor model/provider requested/used, and writer model/provider requested/used.
- Execution summaries that expose selected-model metrics only when deterministic regression actually ran and otherwise return an explicit reason.
- Frontend regression fixture at `data/processed/frontend_demo_regression.csv` with target column `target`.
- Model-documentation coverage artifacts and retrieval tests.
- Deterministic Intake Agent and `WorkflowSpec` runtime contract.
- User-request-driven workflow demo.
- Constrained LangGraph prototype with graceful unavailable behavior when `langgraph` is not installed.
- Lawful source-ingestion policy and policy tests.
- Objective Classifier agent.
- Librarian, Executor, Validator, Software Recommender, and Scientific Writer agents.
- Python/R software recommendation layer.
- LLM provider abstraction for Ollama, Gemini, and Anthropic, with `AUTOSTATS_OLLAMA_MODEL` preferred over `OLLAMA_MODEL` and `gemma3:12b` as the runtime fallback.
- Graceful missing-key behavior for hosted LLM providers.
- Synthetic statistical demo with leakage, multicollinearity, heteroscedasticity, outliers, influence, and overfitting risk.
- Validator report artifacts.
- Objective-dependent demo artifacts.
- Split conformal prediction demo with calibration split, empirical coverage, interval CSV, summary, and Validator report.
- LLM-assisted provider/model-specific report artifacts.
- Gemini fallback model handling for transient 429/503, timeout, and network failures.
- LLM provider comparison artifacts.
- Retrieval-faithfulness, retrieval-backend, source-policy, intake, objective-classifier, software-recommender, Validator, LLM metadata, conformal, LangGraph fallback, and synthetic workflow tests.
- ADR documentation structure.

## Remaining Technical Milestone

The remaining technical milestone is verification/report generation for the final advisor/writer sprint. After that, feature development should freeze and the project should move to final thesis writing/editing.

### 1. Final Advisor/Writer Verification

- Run natural-language intent checks on California Housing and Bike Sharing.
- Run local advisor comparison for heuristic/current advisor behavior versus `deepseek-r1:32b`.
- Rerun citation-faithfulness with the new `UserIntentProfile`, `RecommendationDecision`, and advisor/writer metadata checks.
- Update thesis results from the regenerated reports.

### Archived Ideas Not In Scope For This TFM Freeze

The following ideas are useful future work but should not be implemented before the current thesis freeze.

#### Tuned Nonlinear and GBDT Comparison

Add a stronger prediction comparison after the guarded Ridge baseline:

- `DummyRegressor`;
- OLS;
- `RidgeCV`;
- `LassoCV`;
- `ElasticNetCV`;
- regularized/tuned `RandomForestRegressor`;
- `HistGradientBoostingRegressor`;
- `XGBoostRegressor` if dependency is manageable;
- LightGBM/CatBoost as optional extensions;
- RMSE, MAE, R2, CV RMSE mean/std, generalization gap, training latency, and prediction latency;
- overfitting diagnostics;
- Validator caveats for marginal improvements.

Conformal wrappers should compare:

- Ridge + split conformal;
- ElasticNet + split conformal;
- HistGradientBoosting + split conformal;
- XGBoost + split conformal if available.

The purpose is not to create a leaderboard. The purpose is to demonstrate that the agent can compare admissible model families under objective-specific diagnostics and validation gates.

#### Dataset Adapter and Schema Inspection

Extend Intake beyond CLI-provided fields:

- inspect CSV/Parquet schemas;
- infer numeric, categorical, target, id, time, event, and leakage-suspect columns;
- detect invalid dataset paths;
- generate richer clarification questions;
- preserve deterministic behavior for tests.

#### Retrieval-Faithfulness Expansion

Expand the query set beyond the current core cases:

- leakage and target-derived features;
- calibration and Brier score;
- causal identification;
- Bayesian posterior checks;
- time-series validation;
- GAM/nonparametric model selection;
- tabular GBDT versus deep learning.
- expand objective and model-family coverage for the runtime ModelAdvisor.

#### ChromaDB Dense Retrieval Validation With Dependency Installed

Install and evaluate ChromaDB locally:

- rerun the fixed retrieval benchmark;
- inspect dense misses and lexical wins;
- decide whether hybrid retrieval improves evidence coverage;
- record embedding model and dependency versions.

#### LangGraph Expansion

Expand the prototype only if it preserves:

- explicit `WorkflowSpec` state;
- deterministic Validator gates;
- clear error handling;
- artifact export at each step;
- local loop parity tests.

#### LLM-Assisted Report Validation

Evaluate LLM drafts for:

- unsupported claims;
- missing limitations;
- incorrect source attribution;
- false Validator approval claims;
- causal or uncertainty overclaims.

Record provider, model, prompt template, retrieved source IDs, and Validator status for every run.

#### Calibrated Classification Demo

Add a probability-calibration workflow:

- train/calibration/test split;
- Brier score;
- calibration curve;
- expected calibration error;
- Validator blocking for uncalibrated probability claims.

#### Survival Analysis Demo

Add a censored time-to-event workflow:

- duration variable;
- event indicator;
- censoring summary;
- Kaplan-Meier baseline;
- Cox model candidate;
- proportional hazards diagnostics;
- survival-specific metrics.

#### Causal-Inference Objective Demo

Add an objective-driven causal demo that requires:

- treatment;
- outcome;
- confounders;
- estimand;
- identification assumptions;
- overlap/positivity diagnostics;
- sensitivity-analysis caveats.

## Thesis Chapters Supported

### Introduction and Motivation

Supported by the system's focus on reliable, contextualized AI for statistical modeling decisions.

### Background: RAG

Supported by the source registry, ingestion statuses, chunking strategy, retrieval fallback, lawful ingestion policy, and retrieval-backend benchmark.

### Background: Intelligent Agents

Supported by explicit agent roles, the Intake Agent, `WorkflowSpec`, local orchestration, and the constrained LangGraph prototype.

### System Architecture

Supported by ADR-001 and ADR-005.

### Evidence and Retrieval Design

Supported by ADR-002, ADR-003, ADR-004, ADR-013, source registry schema, source policy, retrieval-faithfulness tests, and retrieval-backend benchmark.

### LLM Integration and Hallucination Mitigation

Supported by ADR-006, Scientific Writer, repair-loop metadata, and Validator unsupported-claim checks.

### Validation and Evaluation

Supported by ADR-007, ADR-008, synthetic demo artifacts, user-workflow artifacts, conformal artifacts, retrieval benchmark artifacts, and the test suite.

### Tool Use and Software Ecosystems

Supported by ADR-009 and the Software Recommender.

### Case Study

Supported by ADR-010 and the synthetic Ridge demo.

### Future Work

Supported by the planned tuned model-comparison, survival, causal, calibrated-classification, Chroma-installed retrieval, and LangGraph-expansion milestones.
