# Reproducibility Checks

Review date: 2026-06-30

## Detected Environment

- Working repository used as source: `/Users/nacho/Documents/Career/Master/TFM3`
- Artifact repository used for final checks: `/tmp/autostats-agent-thesis-artifact-work`
- Python used for checks: `/Users/nacho/Documents/Career/Master/TFM3/.venv/bin/python`
- Python version: 3.14.4
- Node.js version: v26.0.0
- npm version: 11.12.1

The artifact includes `requirements.txt` for a fresh environment. The checks below reused the existing project virtual environment to avoid copying a local `.venv` into the artifact.

## Commands Executed

```bash
PYTHONPATH=src /Users/nacho/Documents/Career/Master/TFM3/.venv/bin/python -m pytest --collect-only -q

cd frontend
npm ci
npm run build

cd ..
PYTHONPATH=src /Users/nacho/Documents/Career/Master/TFM3/.venv/bin/python -m pytest -q

PYTHONPATH=src /Users/nacho/Documents/Career/Master/TFM3/.venv/bin/python scripts/evaluate_citation_faithfulness.py \
  --reports-dir thesis_artifacts/reproduction_checks/citation_faithfulness_2026_06_30
```

## Results

- Required artifact paths were present: `README.md`, `LICENSE`, `.gitignore`, `.env.example`, `src/`, `scripts/`, `tests/`, `reports/`, `data/`, `frontend/`, `docs/artifact_index.md`, and `vectorstore/fallback_index.jsonl`.
- Test collection: 139 tests collected.
- Full test suite: 139 passed, 1 warning, completed in 335.27 seconds after frontend dependencies were installed.
- Warning observed: ChromaDB telemetry uses an asyncio API deprecated for future Python versions.
- Frontend dependency install and build: `npm ci` and `npm run build` completed. npm reported 3 dependency vulnerabilities in the local demo dependency tree: 1 low, 1 moderate, and 1 high.
- Citation-faithfulness audit rerun in a separate output directory: overall status `pass`, 0 failed checks, 0 warnings, 0 unsupported claims, 0 metric mismatches, 0 missing evidence, 0 caveat failures, and 0 architecture failures.
- Generated dependency/build/cache folders from the checks were removed after verification: `frontend/node_modules/`, `frontend/dist/`, `.pytest_cache/`, `__pycache__/`, and `vectorstore/chroma/`.

## Tests That Passed

- All collected Python tests passed under the reused project virtual environment after frontend dependencies were installed.
- The test suite includes API, workflow, retrieval, source registry, validator, citation-faithfulness, matrix/case-study runner, frontend source/build, and frontend presentation checks.

## Tests That Failed

- None in the full suite.

## Tests Omitted

- None from the collected pytest suite.
- Fresh Python environment installation was not performed inside this artifact directory; instead, the existing project virtual environment was reused.

## Scripts Not Executed

The following scripts were not rerun during artifact preparation because they can be slow, call local Ollama models, depend on Chroma availability, or require hosted-provider credentials:

- `scripts/run_end_to_end_workflow_matrix.py`
- `scripts/run_real_dataset_case_studies.py`
- `scripts/run_natural_language_intent_checks.py`
- `scripts/run_local_advisor_model_comparison.py`
- `scripts/run_standalone_llm_baseline_check.py`

The recorded reports produced by those workflows are included under `reports/`, including the 2026-06-30 LLM-generated intent extension and writer-enabled local advisor comparison.

## Ollama, Chroma, and Hosted Providers

- Ollama-dependent runs require a local Ollama server and the relevant models, especially `deepseek-r1:32b` and `gemma3:12b`.
- Local advisor/writer runs can take several minutes per row on the tested environment.
- `vectorstore/fallback_index.jsonl` is included for lightweight lexical retrieval inspection.
- `vectorstore/chroma/` is excluded because it is a generated, environment-specific persistent dense index.
- Hosted providers such as Anthropic and Gemini require credentials and network availability; credentials are not included.

## Interpretation

The artifact is suitable for inspecting the code, tests, scripts, reports, source registry, datasets, and recorded outputs cited by the thesis. It should not be read as a guarantee of bitwise reproduction for local LLM or hosted-provider outputs.
