# DoWhy Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports causal-inference objective gating.

Key curated points:

- Causal workflows require an estimand, treatment, outcome, and assumptions about confounding and identification.
- Graphs or structural assumptions make the causal question explicit before estimation.
- Refutation and sensitivity checks help probe whether causal claims are robust to modeling choices.
- Predictive association alone is insufficient for treatment-effect claims.
- The Intake Agent should ask for missing treatment and outcome fields before causal execution.

AutoStats rule support: block causal language unless identification assumptions and treatment/outcome structure are present.
