# ADR-015: Final MVP App and ModelAdvisor

## Status

Accepted

## Context

The project already had intake, retrieval, deterministic regression execution, evidence cards, software recommendations, and Validator gates. The remaining MVP gap was the user-facing recommendation layer: the system needed to combine objective classification, diagnostics, source provenance, and Python/R software documentation into one structured recommendation artifact, then expose that result through a local interface and a browser-based product layer.

The design also needed to preserve the thesis claim that LLMs may draft text but cannot approve or invent final statistical recommendations. After the first product milestone shipped, the app also needed product-safe answer behavior and honest metric semantics: no deterministic prose should appear as a successful repaired recommendation answer, validator-guided LLM retries should be bounded and recorded, and predictive metrics should only be shown when the executor actually ran.

## Alternatives Considered

### Option A: Add a full AutoML planner

Pros:

- Could search many model families automatically.
- Could make the demo look more general.

Cons:

- High implementation and evaluation cost.
- Would weaken the project focus on evidence-grounded recommendations.
- Harder to enforce objective-specific clarification gates for causal, survival, and time-series workflows.

### Option B: Add only a frontend over the existing workflow

Pros:

- Fastest path to a usable local demo.
- Low risk to the deterministic workflow.

Cons:

- Would not close the recommendation-evidence gap.
- Would leave the model/software documentation corpus unused at runtime.

### Option C: Add a bounded ModelAdvisor plus local web app

Pros:

- Uses the source-to-model-family map at runtime.
- Keeps the deterministic workflow and Validator as the authority.
- Produces thesis-friendly structured artifacts.
- Supports clarification blocks for objectives that are not executable yet.

Cons:

- Does not execute every recommended family.
- Still requires future citation-faithfulness evaluation.

## Decision

Implement a bounded `ModelAdvisorAgent`, a `ModelRecommendation` contract, `RecommendationReport` JSON/Markdown artifacts, final natural-language answer artifacts, a bounded Validator-guided LLM repair loop with answer-source metadata, explicit execution metadata, retrieval-backend fallback metadata, and a local React/Vite frontend backed by FastAPI that defaults to Ollama `gemma3:12b` and Chroma while keeping deterministic/JSONL fallbacks hidden but available.

## Rationale

This option fits the current MVP because it converts the evidence corpus into a runtime decision layer without pretending to be a full AutoML platform. It allows the system to recommend regularized regression and conformal wrappers for the supported deterministic workflow, while blocking executable recommendations for causal, survival, and time-series objectives until required design fields are supplied.

The web app remains a thin local interface over the same audited workflow rather than a separate decision path. The main view is simplified to dataset upload, target selection, and a natural-language question, while technical provider/backend controls, answer metadata, execution semantics, and artifact downloads are moved into a secondary detail panel.

The repair loop keeps the Validator authoritative without letting deterministic prose masquerade as a successfully repaired answer. If every draft fails review, the product returns a plain-language failure or clarification message instead. Execution metadata also keeps recommendation-only paths honest by not surfacing predictive metrics that were never computed.

## Consequences

Enabled:

- `reports/model_recommendation_report.json`
- `reports/model_recommendation_report.md`
- `reports/final_natural_language_answer.md`
- `reports/final_natural_language_answer_metadata.json`
- frontend workflow execution through `src/autostats_agent/api/server.py` and `frontend/`
- downloadable JSON/Markdown artifacts plus answer-source, execution, and retrieval metadata from the local web app
- safe failure or clarification shells instead of deterministic successful fallback answers

Limitations:

- The ModelAdvisor is not a full AutoML planner.
- Causal, survival, and time-series execution remain future work.
- The frontend is local-first and not a deployed service.
- `app.py` can remain as a secondary legacy compatibility surface, but it is not the primary MVP path.
- Citation-faithfulness checks need to be expanded beyond structured source ID validation.

## Relation to RAG + Agents Thesis

This decision makes the agent architecture more explicit: Intake defines the task, retrieval supplies evidence, Executor supplies diagnostics, ModelAdvisor proposes a bounded recommendation, Validator approves or blocks it, and Scientific Writer communicates the result without authority to override the gate.

It also exposes a practical RAG limitation: not every registered source is passage-grounded, so the recommendation report must preserve evidence status and retrieval backend metadata.

## Validation or Evidence

Supporting implementation and tests:

- `src/autostats_agent/agents/model_advisor.py`
- `src/autostats_agent/orchestration/recommendation_report.py`
- `src/autostats_agent/rag/backend.py`
- `src/autostats_agent/api/server.py`
- `frontend/src/App.jsx`
- `scripts/generate_frontend_demo_dataset.py`
- `tests/test_model_advisor.py`
- `tests/test_recommendation_report.py`
- `tests/test_validator_model_recommendations.py`
- `tests/test_scientific_writer_grounding.py`
- `tests/test_retrieval_backend_fallback.py`
- `tests/test_api_recommend.py`
- `tests/test_frontend_build.py`
- `tests/test_frontend_smoke.py`
- `tests/test_frontend_handler.py`
- `tests/test_frontend_metrics_display.py`
- `tests/test_llm_repair_loop.py`
- `tests/test_natural_language_answer_style.py`
- `tests/test_ollama_defaults.py`
- `tests/test_validator_blocks_unsupported_claims.py`

Expected verification commands:

- `PYTHONPATH=src .venv/bin/python -m autostats_agent.ingest`
- `.venv/bin/python -m compileall src app.py`
- `.venv/bin/python scripts/demo_user_workflow.py --request "Compare linear and nonlinear regression models, report diagnostics, and generate 90 percent prediction intervals for target." --dataset data/processed/generalized_workflow_fixture.csv --target target --llm-provider ollama --retrieval-backend chroma --target-coverage 0.9`
- `.venv/bin/python scripts/generate_frontend_demo_dataset.py`
- `.venv/bin/python scripts/demo_user_workflow.py --request "Recommend a model and software workflow for predicting target with 90 percent prediction intervals." --dataset data/processed/frontend_demo_regression.csv --target target --llm-provider ollama --retrieval-backend chroma --target-coverage 0.9`
- `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_llm_repair_loop.py tests/test_api_recommend.py tests/test_frontend_metrics_display.py tests/test_natural_language_answer_style.py tests/test_validator_blocks_unsupported_claims.py`
- `.venv/bin/python -m uvicorn src.autostats_agent.api.server:app --host 127.0.0.1 --port 8000`
- `cd frontend && npm install && npm run build`
- `curl -s http://127.0.0.1:8000/api/health`
- `curl -X POST -F "dataset_file=@data/processed/frontend_demo_regression.csv" -F "target=target" -F "question=Recommend a model and software workflow for predicting target with 90 percent prediction intervals." -F "target_coverage=0.90" -F "llm_provider=ollama" -F "retrieval_backend=chroma" http://127.0.0.1:8000/api/recommend`
- `curl http://127.0.0.1:5173/api/health`
- `curl -X POST -F "dataset_file=@data/processed/frontend_demo_regression.csv" -F "target=target" -F "question=Recommend a model and software workflow for predicting target with 90 percent prediction intervals." http://127.0.0.1:5173/api/recommend`
- `.venv/bin/python -m pytest -q`
