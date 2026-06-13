# AutoStats-Agent Thesis Reproducibility Artifact

This repository accompanies the master's thesis:

**AutoStats-Agent: An Agentic RAG System for Evidence-Grounded Statistical Workflow Recommendation**

This repository is a reproducibility artifact accompanying the thesis. It is not a production-ready software release.

AutoStats-Agent is a local research prototype for evidence-grounded statistical workflow recommendation in bounded tabular regression settings. It combines deterministic model execution, retrieval over registered methodological/software sources, structured advisor decisions, Validator checks, optional LLM-assisted writing, and recorded reports.

## Repository Structure

```text
.
├── app.py
├── data/
├── docs/
│   ├── adr/
│   ├── artifact_index.md
│   └── reproducibility_checks.md
├── frontend/
├── reports/
├── scripts/
├── src/
├── tests/
├── thesis_artifacts/
└── vectorstore/fallback_index.jsonl
```

`reports/` contains recorded evidence used in the thesis. These files are intentionally included so results can be inspected even when the original local LLM environment is unavailable.

## Basic Installation

Python 3.10+ is expected. The artifact was prepared from a Python 3.14 local environment, but the code is written for Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run tests:

```bash
PYTHONPATH=src python -m pytest -q
```

The frontend tests require Node.js and frontend dependencies:

```bash
cd frontend
npm ci
npm run build
```

## Minimal Inspection Path

```bash
# 1. Inspect recorded thesis reports
ls reports/

# 2. Inspect artifact traceability
cat docs/artifact_index.md

# 3. Collect the test suite
PYTHONPATH=src python -m pytest --collect-only -q

# 4. Run lightweight deterministic citation-faithfulness audit
PYTHONPATH=src python scripts/evaluate_citation_faithfulness.py \
  --reports-dir thesis_artifacts/reproduction_checks/citation_faithfulness
```

## Main Scripts

The thesis reports were produced by scripts in `scripts/`. Some are expensive because they call local LLMs.

```bash
PYTHONPATH=src python scripts/run_end_to_end_workflow_matrix.py
PYTHONPATH=src python scripts/run_real_dataset_case_studies.py
PYTHONPATH=src python scripts/run_natural_language_intent_checks.py
PYTHONPATH=src python scripts/run_local_advisor_model_comparison.py
PYTHONPATH=src python scripts/evaluate_citation_faithfulness.py
PYTHONPATH=src python scripts/run_standalone_llm_baseline_check.py
```

Do not assume these commands will reproduce bit-identical LLM output. They depend on local/provider runtime state.

## Recorded Reports

The key reports referenced by the thesis are:

- `reports/end_to_end_workflow_matrix.md`
- `reports/real_dataset_case_studies.md`
- `reports/natural_language_intent_checks.md`
- `reports/llm_default_intent_checks_2026_06_30/natural_language_intent_checks.md`
- `reports/local_advisor_model_comparison.md`
- `reports/llm_default_local_advisor_comparison_2026_06_30/local_advisor_model_comparison.md`
- `reports/citation_faithfulness_report.md`
- `reports/operational_validation_ollama_timeout_postfix.md`
- `reports/standalone_llm_baseline_check.md`

The recorded reports are included so that the thesis results can be inspected even when the exact local LLM environment is not available.

## Local Dependencies and Limits

- Ollama is used by the local LLM path.
- The recorded local advisor path uses `deepseek-r1:32b`.
- The recorded local writer path uses `gemma3:12b`.
- Chroma is the dense retrieval backend when the local index and dependencies are available.
- `vectorstore/fallback_index.jsonl` is included as a small lexical fallback index; the persistent Chroma store is intentionally excluded and can be rebuilt.
- Anthropic and Gemini adapters exist but require provider credentials and network access.
- Some recorded local LLM runs report latencies around 240-580 seconds.

This artifact should be read as a thesis evidence package: code, tests, scripts, data fixtures, recorded outputs, and traceability notes. It is not a deployed app, a multi-user system, or an exhaustive AutoML benchmark.
