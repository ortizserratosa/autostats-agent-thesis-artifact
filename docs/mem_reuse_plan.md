# Reuse Plan For The Previous TFM Memory

This document records how the previous `mem/` material should be reused for the AutoStats-Agent thesis. The previous project studied agentic and RAG workflows for automatic price reporting. That product is no longer the technical contribution of the current repository, so reuse must be selective.

## Reusable Material

- **University template:** `mem/memoria.tex` provides the UC3M report structure, cover layout, typography, figure/table styling, APA bibliography setup, and front-matter order.
- **Visual assets:** `mem/imagenes/logo_UC3M.png` and `mem/imagenes/creativecommons.png` can be referenced by the new LaTeX shell.
- **Literature review framing:** sections on RAG, agentic workflows, tool use, memory, grounding, QA, and evaluation are useful after reframing them from economic reporting to statistical workflow assistance.
- **Bibliographic seeds:** `mem/referencias.bib` includes candidate references on RAG, ReAct, Toolformer, Gorilla, multi-agent debate, Self-Refine, Chain-of-Verification, RAGAS, FACTSCORE, table-to-text faithfulness, and program-aided reasoning.
- **Academic style:** the prior memory is useful for tone, chapter pacing, tables, and explicit threat-to-validity discussion.

## Material Not To Reuse Directly

- The old product description: supermarket price monitoring, Mercadona capture, CPI/HICP comparison, ECOICOP mapping, energy APIs, and weekly cost-of-living reporting are obsolete for this thesis.
- The old benchmark claims: the 2026-04-17 price-reporting freeze and longitudinal replication are not evidence for AutoStats-Agent.
- Domain-specific assumptions: retailer representativeness, INE publication lag, basket coverage, and news curation do not transfer to tabular regression workflows.
- Old hypotheses about price divergence and narrative complexity should be replaced by research questions about validated statistical recommendations, provider/backend robustness, and citation faithfulness.

## References That Can Serve

- RAG and retrieval: Lewis et al. on RAG; RAGAS; RAG best-practice and Agentic RAG survey references from `mem/referencias.bib`.
- Tool-augmented and agentic workflows: ReAct, Toolformer, Gorilla, Reflexion, Self-Refine, multi-agent debate, Generative Agents, and MemGPT references.
- Grounding and evaluation: FACTSCORE, Chain-of-Verification, AVeriTeC, AgentBench, table-to-text faithfulness references such as ToTTo, DART, and PARENT.
- Computation/tool delegation: PAL and Program of Thoughts references can support the deterministic-execution boundary.

## References To Verify Or Supplement

- Conformal prediction: add and verify primary references for split conformal prediction and exchangeability assumptions.
- Model selection and tabular prediction: add references for regularized linear models, tree ensembles, gradient boosting, and applied predictive modeling.
- Statistical diagnostics: add references for multicollinearity/VIF, heteroscedasticity, robust covariance, influence diagnostics, and leakage-aware validation.
- Local versus hosted LLMs: add current, citable sources only if needed; avoid vendor marketing as the main evidence base.
- Citation faithfulness and grounded generation: verify whether the thesis should cite RAGAS, FACTSCORE, Chain-of-Verification, and claim-level evaluation work directly.

## Gaps For The New Memory

- A new problem statement centered on statistical assistance for tabular regression, not price reporting.
- A system-design chapter explaining `WorkflowSpec`, dataset inspection, deterministic model execution, diagnostics, conformal intervals, RAG, ModelAdvisor, LLM writing, Validator gates, and frontend/API separation.
- An evaluation chapter covering synthetic fixtures, real public datasets, provider/backend matrix, answer validation, citation-faithfulness checks, and operational robustness.
- Results tables for the existing 12-row synthetic matrix, the real-dataset case studies, and the citation-faithfulness evaluator.
- A discussion of advisor-versus-executor behavior, especially when ModelAdvisor remains conservative while the executor selects `hist_gradient_boosting`.

## Reuse Risks

- Accidentally describing the old price-monitoring workflow as if it were still the current product.
- Carrying over empirical claims from the old benchmark into a different system and task.
- Reusing citations without checking whether they support the new statistical-workflow claim.
- Overstating RAG or agentic autonomy when the implemented system is intentionally constrained and Validator-gated.
- Treating synthetic fixtures as sufficient evidence without clearly separating them from real public dataset case studies.
