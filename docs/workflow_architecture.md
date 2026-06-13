# AutoStats-Agent Workflow Architecture

This document describes the current MVP workflow as implemented, not an ideal future architecture. The product path is a local React/Vite frontend backed by FastAPI, with Chroma retrieval requested by default, Ollama `deepseek-r1:32b` used for local advisor reasoning, and Ollama `gemma3:12b` used for validated final answers when available. JSONL retrieval and deterministic prose remain fallback/test paths.

## End-to-End Flow

```mermaid
flowchart TD
    UI[React chat frontend] --> API[FastAPI /api/recommend]
    API --> Upload[Save CSV/Parquet upload]
    Upload --> Intake[IntakeAgent creates WorkflowSpec]
    Intake --> Intent[UserIntentProfile: rich preference profile]
    Intent --> RAG[Intent-aware retrieval: Chroma requested, JSONL fallback]
    Intake --> Gate{WorkflowSpec ready?}
    Gate -- no --> Advisor[ModelAdvisor clarification recommendation]
    Gate -- yes --> Inspect[Dataset schema inspection]
    Inspect --> RuntimeGate{Dataset executable?}
    RuntimeGate -- no --> Advisor
    RuntimeGate -- yes --> Exec[Deterministic regression executor]
    Exec --> Models[OLS, RidgeCV, LassoCV, RandomForest, HistGradientBoosting]
    Models --> Diagnostics[Diagnostics and conformal intervals]
    Diagnostics --> MetricsRAG[Metrics-aware retrieval refresh]
    MetricsRAG --> Advisor
    Diagnostics --> Validator[Validator gates]
    RAG --> Advisor
    Validator --> Advisor
    Advisor --> Decision[RecommendationDecision]
    Decision --> Report[Recommendation JSON/Markdown]
    Report --> Writer[ScientificWriter LLM draft]
    Writer --> Repair[Validator-guided repair loop]
    Repair --> Artifacts[Final answer and metadata artifacts]
    Artifacts --> API
    API --> UI
```

## Contracts And Artifacts

- Input contract: uploaded `.csv` or `.parquet`, target column, natural-language question, target coverage, LLM provider, and retrieval backend.
- Runtime contract: `WorkflowSpec` records user request, objective, target, dataset path, problem type, required diagnostics, missing information, and clarification questions.
- Main output artifacts: workflow spec, user intent profile, clarification questions, evidence summary, diagnostics, recommendation decision, validator report, recommendation report JSON/Markdown, final answer Markdown, final answer metadata, and matrix audit reports when the audit runner is used.
- API response: separates `answer_markdown`, structured recommendation, diagnostics summary, execution summary, validator report, evidence sources, generation/retrieval metadata, and artifact downloads.
- Thesis evaluation artifacts now also include real public dataset case-study reports and deterministic citation-faithfulness reports.

## Workflow Stages

1. Frontend collects a dataset, target, and question without exposing fallback controls in the main UI.
2. FastAPI saves the upload under `data/uploads/api/` and calls the shared workflow entrypoint.
3. IntakeAgent creates a constrained `WorkflowSpec`; unsupported or underspecified tasks stop at clarification gates.
4. UserIntentProfile records graded priorities, software preference, uncertainty needs, audience, risk tolerance, requested outputs, constraints, negative preferences, ambiguities, and a free-text intent summary.
5. Retrieval requests Chroma by default from the intent-aware query and records whether JSONL fallback was used.
6. Dataset inspection infers numeric, categorical, ID-like, time-like, high-missingness, and high-cardinality categorical columns.
7. The regression executor runs bounded candidate models, split-aware preprocessing, diagnostics, and split conformal intervals.
8. Retrieval is refreshed with the executor winner, baselines, diagnostics, and conformal interval requirements.
9. Validator blocks unsupported inference, leakage, unsafe OLS claims, unsupported conformal claims, and ungrounded recommendations.
10. ModelAdvisor builds a RecommendationDecision from the full intent profile, executor metrics, diagnostics, conformal results, evidence, software preference, and Validator constraints.
11. ScientificWriter drafts the final answer with the configured writer model and retries bounded repairs when Validator review rejects unsupported claims.
12. Artifacts are written to `reports/` or an isolated run directory; the frontend presents the answer first and keeps details downloadable.

## Product And Fallback Paths

- Product path: Chroma retrieval plus local advisor `deepseek-r1:32b` and writer `gemma3:12b`, with final user-facing prose shown only after Validator approval.
- Retrieval fallback: JSONL lexical retrieval when Chroma is unavailable, empty, or explicitly selected for control runs.
- Provider fallback: if Ollama or Anthropic is unavailable, the product records `provider_unavailable` and returns a plain-language failure or clarification message instead of deterministic recommendation prose.
- Deterministic prose: retained for tests, internal structured artifacts, and safe shells; it is not the successful product path.

## Thesis Evaluation Flow

The thesis-facing evaluation uses the same workflow entrypoint as the product and CLI demos. The synthetic matrix remains useful for controlled stress tests, while real public datasets under `data/real/` test whether the same execution, retrieval, validation, and answer-generation path remains defensible outside generated fixtures.

Real case studies are written to `reports/real_dataset_case_studies.json`, `reports/real_dataset_case_studies.md`, and isolated run directories under `reports/real_dataset_runs/`. Each row records dataset provenance, target, provider/backend requested and used, fallback status, selected executor model, ModelAdvisor family, predictive metrics, conformal interval metrics, warnings, evidence source IDs, latency, repair-loop status, and qualitative assessment.

Citation-faithfulness evaluation is a post-generation audit. It checks whether cited source IDs exist, whether row-level metrics match machine-readable diagnostics, whether required caveats appear when diagnostics demand them, whether unsupported overclaims appear, whether advisor/writer metadata is complete, and whether provider/backend transparency is complete. This evaluator is deterministic and does not use an LLM judge.

## Failure Modes

- Missing dataset, target, unsupported extension, or non-regression target: structured clarification questions are written and no executable model comparison is claimed.
- Chroma failure: JSONL retrieval is used and the fallback reason is persisted in diagnostics and recommendation metadata.
- LLM provider unavailable: final answer metadata records provider/model request, unavailable status, setup guidance in audit reports, and no validated final answer is presented.
- LLM unsupported claims: the repair loop retries; exhausted attempts produce a safe failure message and keep structured artifacts available.
- Statistical diagnostic issues: unsafe inference claims are blocked, while prediction metrics may still be reported with caveats.
- Real-dataset limitations such as target censoring, temporal structure, and categorical encodings are recorded as dataset-level caveats rather than hidden in prose.
