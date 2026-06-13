# Artifact Index

This table maps the thesis-visible artifacts to paths in this repository. `Recorded output` means the file is included as evidence used by the thesis rather than regenerated during artifact preparation.

| Artifact | Repository path | Type | Thesis chapter/section | Purpose | Reproducibility note | Status |
|---|---|---|---|---|---|---|
| Synthetic provider/backend matrix | `reports/end_to_end_workflow_matrix.md` | Report | Chapters 6-7 | Supports controlled synthetic workflow results | Recorded output; rerun can call local Ollama and may be slow | PRESENT |
| Synthetic provider/backend matrix data | `reports/end_to_end_workflow_matrix.json` | Report data | Chapters 6-7 | Machine-readable matrix rows and artifact paths | Recorded output | PRESENT |
| Synthetic per-run records | `reports/end_to_end_runs/` | Run directory | Chapters 6-7 | Row-level workflow records behind the matrix | Recorded output | PRESENT |
| Real public dataset case studies | `reports/real_dataset_case_studies.md` | Report | Chapters 6-7 | Supports California Housing and Bike Sharing case-study results | Recorded output; rerun can call local Ollama and may be slow | PRESENT |
| Real public dataset case-study data | `reports/real_dataset_case_studies.json` | Report data | Chapters 6-7 | Machine-readable case-study rows and artifact paths | Recorded output | PRESENT |
| Real public dataset per-run records | `reports/real_dataset_runs/` | Run directory | Chapters 6-7 | Row-level records behind the real case studies | Recorded output | PRESENT |
| Natural-language intent checks | `reports/natural_language_intent_checks.md` | Report | Chapters 6-7 | Supports intent-sensitivity results | Recorded output; answer mode is deterministic test mode | PRESENT |
| Natural-language intent check data | `reports/natural_language_intent_checks.json` | Report data | Chapters 6-7 | Machine-readable intent-check rows | Recorded output | PRESENT |
| Natural-language intent per-run records | `reports/natural_language_intent_runs/` | Run directory | Chapters 6-7 | Row-level records behind intent checks | Recorded output | PRESENT |
| LLM-generated-prose intent extension | `reports/llm_default_intent_checks_2026_06_30/natural_language_intent_checks.md` | Report | Chapter 7.4.1 | Checks whether intent-sensitive behavior remains visible with Ollama writer prose and Validator gating | Recorded output; rerun calls local Ollama and may be slow | PRESENT |
| LLM-generated-prose intent extension data | `reports/llm_default_intent_checks_2026_06_30/natural_language_intent_checks.json` | Report data | Chapter 7.4.1 | Machine-readable extension rows | Recorded output | PRESENT |
| LLM-generated-prose intent per-run records | `reports/llm_default_intent_checks_2026_06_30/natural_language_intent_runs/` | Run directory | Chapter 7.4.1 | Row-level records behind the extension | Recorded output | PRESENT |
| Local advisor comparison | `reports/local_advisor_model_comparison.md` | Report | Chapters 6-8 | Supports heuristic versus `deepseek-r1:32b` advisor comparison | Recorded output; local advisor run is slow | PRESENT |
| Local advisor comparison data | `reports/local_advisor_model_comparison.json` | Report data | Chapters 6-8 | Machine-readable advisor comparison rows | Recorded output | PRESENT |
| Local advisor comparison per-run records | `reports/local_advisor_model_comparison_runs/` | Run directory | Chapters 6-8 | Row-level records for heuristic and local advisor rows | Recorded output | PRESENT |
| Writer-enabled local advisor comparison | `reports/llm_default_local_advisor_comparison_2026_06_30/local_advisor_model_comparison.md` | Report | Chapter 7.5 | Complements the local advisor comparison with Ollama writer and Validator outcomes | Recorded output; local advisor/writer run is slow | PRESENT |
| Writer-enabled local advisor comparison data | `reports/llm_default_local_advisor_comparison_2026_06_30/local_advisor_model_comparison.json` | Report data | Chapter 7.5 | Machine-readable writer-enabled advisor comparison rows | Recorded output | PRESENT |
| Writer-enabled local advisor per-run records | `reports/llm_default_local_advisor_comparison_2026_06_30/local_advisor_model_comparison_runs/` | Run directory | Chapter 7.5 | Row-level records for heuristic and DeepSeek advisor rows | Recorded output | PRESENT |
| Citation-faithfulness audit | `reports/citation_faithfulness_report.md` | Report | Chapters 5-7 | Supports post-generation evidence/metric/caveat audit | Deterministic audit report | PRESENT |
| Citation-faithfulness audit data | `reports/citation_faithfulness_report.json` | Report data | Chapters 5-7 | Machine-readable audit result | Deterministic audit report | PRESENT |
| Timeout post-fix operational validation | `reports/operational_validation_ollama_timeout_postfix.md` | Report | Chapters 6-8 | Supports local Ollama timeout and provider-status interpretation | Recorded operational note; no experiments rerun for the report | PRESENT |
| Pre-fix advisor/writer records | `reports/advisor_writer_real_case_studies_2026_05_22/` | Run directory | Chapter 7 timeout validation | Source records for timeout interpretation | Recorded output | PRESENT |
| Post-fix advisor/writer records | `reports/advisor_writer_real_case_studies_2026_05_22_ollama_post_fix/` | Run directory | Chapter 7 timeout validation | Source records for timeout follow-up interpretation | Recorded output | PRESENT |
| Standalone LLM baseline check | `reports/standalone_llm_baseline_check.md` | Report | Chapter 7 | Illustrative auditability contrast against standalone LLM answer | Recorded output; not an accuracy benchmark | PRESENT |
| Standalone LLM baseline data | `reports/standalone_llm_baseline_check.json` | Report data | Chapter 7 | Machine-readable standalone contrast | Recorded output | PRESENT |
| Citation-faithfulness script | `scripts/evaluate_citation_faithfulness.py` | Script | Chapter 5 | Implements deterministic post-generation audit | Can be rerun without replacing recorded reports if output dir is separate | PRESENT |
| End-to-end workflow matrix runner | `scripts/run_end_to_end_workflow_matrix.py` | Script | Chapters 6-7 | Generates synthetic provider/backend matrix | Expensive; may call Ollama | PRESENT |
| Real dataset case-study runner | `scripts/run_real_dataset_case_studies.py` | Script | Chapters 6-7 | Generates real public dataset case-study reports | Expensive; may call Ollama | PRESENT |
| Natural-language intent runner | `scripts/run_natural_language_intent_checks.py` | Script | Chapters 6-7 | Generates intent-sensitivity checks | Expensive; may call Ollama | PRESENT |
| Local advisor comparison runner | `scripts/run_local_advisor_model_comparison.py` | Script | Chapters 6-8 | Compares heuristic and local advisor paths | Expensive; local advisor may take several minutes | PRESENT |
| Standalone LLM baseline runner | `scripts/run_standalone_llm_baseline_check.py` | Script | Chapter 7 | Generates standalone LLM contrast | Calls local Ollama | PRESENT |
| Operational validation generation script | `scripts/operational_validation_ollama_timeout_postfix.py` | Script | Chapter 7 timeout validation | No dedicated script existed in the working repository | The included report is derived from recorded follow-up notes | MISSING |
| Source package | `src/autostats_agent/` | Source code | Chapters 4-5 | Implements workflow, agents, RAG, diagnostics, API, and validation | Inspectable source code | PRESENT |
| Test suite | `tests/` | Tests | Chapter 5 | Verifies core workflow, RAG, API, frontend, runners, and validators | Requires Python dependencies; frontend tests also require Node/npm | PRESENT |
| Synthetic fixtures | `data/demo/` | Data | Chapters 6-7 | Controlled regression fixtures | Small CSV fixtures | PRESENT |
| Public case-study datasets | `data/real/` | Data | Chapters 6-7 | Prepared California Housing and Bike Sharing case-study data | Small prepared public datasets; `.sklearn_cache` excluded | PRESENT |
| RAG source registry and text | `data/rag_sources/` | Data | Chapters 4-5 | Registered methodological/software sources for retrieval | Curated local text and metadata | PRESENT |
| Model knowledge map | `data/model_knowledge/` | Data | Chapter 5 | Maps source IDs to model/software families | Small YAML metadata | PRESENT |
| JSONL fallback retrieval index | `vectorstore/fallback_index.jsonl` | Index | Chapters 5-7 | Lightweight lexical fallback/control retrieval index | Included; Chroma persistent store excluded | PRESENT |
| Chroma persistent vector store | `vectorstore/chroma/` | Local generated index | Chapters 5-7 | Dense retrieval store used when locally built | Excluded because it is generated and environment-specific | EXCLUDED |
| React local frontend demo | `frontend/` | Demo frontend | Chapter 5 | Local inspection surface for workflow outputs | Not production-ready; dependencies excluded | PRESENT |
