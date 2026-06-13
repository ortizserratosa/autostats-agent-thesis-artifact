# ADR-010: Demo Design and Ridge Recommendation

## Status

Accepted

## Context

The synthetic demo must demonstrate not only model fitting, but also how AutoStats-Agent detects statistical failure modes and blocks unsafe recommendations. The demo must be reproducible and thesis-ready.

## Alternatives Considered

### Option A: Simple Clean Synthetic Data

Pros:

- Easy to understand and fast to run.
- Lower risk of unstable diagnostics.
- Good for introductory examples.

Cons:

- Does not exercise Validator blocking.
- Fails to demonstrate leakage, collinearity, heteroscedasticity, or overfitting.
- Weak evidence for a thesis about robust RAG-agent systems.

### Option B: Real Dataset

Pros:

- More realistic.
- Useful for applied interpretation.
- Can show real data quality issues.

Cons:

- Licensing and reproducibility may be harder.
- True data-generating process is unknown.
- Failure modes may not be controllable.

### Option C: Adversarial Synthetic Data with Statistical Failure Modes

Pros:

- Reproducible.
- Makes leakage, multicollinearity, heteroscedasticity, influence, and overfitting observable.
- Directly tests Validator behavior.
- Supports precise thesis discussion of diagnostics.

Cons:

- Not a substitute for domain-specific validation.
- May appear artificial if not documented carefully.
- Recommendations must not be overgeneralized.

## Decision

Use adversarial synthetic data for the MVP because it makes statistical failure modes observable, reproducible, and testable.

## Rationale

The demo intentionally includes a leakage feature that must be excluded, severe multicollinearity between `x1_signal` and `x2_collinear`, heteroscedasticity, vertical outliers, high-influence observations, an irrelevant feature, and a flexible model that overfits. This lets the Validator demonstrate meaningful blocking rather than rubber-stamping the best-looking metric.

## Consequences

The demo is excellent for validating system behavior but should not be interpreted as a domain model. Future demos should add real open datasets, conformal prediction intervals, survival analysis, and causal-inference objective workflows.

## Relation to RAG + Agents Thesis

The demo shows the full RAG-agent loop: evidence retrieval informs rules, the Executor computes diagnostics, the Validator blocks unsafe claims, and the Scientific Writer reports limitations. It is a compact experimental setting for studying robust AI system behavior.

## Validation or Evidence

- Leakage feature `leakage_proxy` is detected and excluded.
- Severe multicollinearity is detected with max VIF about 359.77.
- Breusch-Pagan p-value is about 0.03999.
- High-influence observations are detected.
- Random Forest is blocked due to about 66% generalization gap.
- Ridge is approved conservatively after leakage exclusion.
- The report explicitly says Ridge does not strongly dominate OLS predictively and that the RMSE improvement is marginal.
- `reports/synthetic_demo_metrics.json`.
- `reports/synthetic_demo_validator_report.json`.
- `reports/synthetic_demo_summary.md`.
