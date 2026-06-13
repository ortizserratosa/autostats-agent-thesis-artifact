# ADR-011: Conformal Prediction Workflow

## Status

Accepted

## Context

AutoStats-Agent needs an uncertainty workflow that is more defensible than reporting point predictions alone. The workflow must be reproducible, evidence-grounded, and explicit about the assumptions behind any coverage statement.

## Alternatives Considered

### Option A: Parametric Prediction Intervals

Pros:

- Familiar for linear models.
- Fast to compute.
- Easy to explain when assumptions hold.

Cons:

- Depends on model and error-distribution assumptions.
- Fragile under heteroscedasticity, nonlinearity, and misspecification.
- Does not exercise the RAG/Validator distinction between assumptions and claims.

### Option B: Bootstrap Intervals

Pros:

- Flexible and familiar in applied workflows.
- Can quantify estimator variability.
- Works with many model classes.

Cons:

- Coverage depends on resampling design and assumptions.
- More computationally expensive.
- Easy to conflate coefficient uncertainty with prediction uncertainty.

### Option C: Split Conformal Prediction

Pros:

- Provides finite-sample marginal coverage under exchangeability.
- Separates model fitting from calibration.
- Works around any point predictor.
- Produces clear Validator checks for calibration leakage, empirical coverage, and overclaiming.

Cons:

- Intervals can be wide.
- The basic method does not guarantee conditional coverage for every subgroup.
- Requires a calibration split, reducing training data.

## Decision

Implement a split conformal regression demo around the existing synthetic Ridge baseline. The demo uses train, calibration, and test splits; computes absolute residual calibration scores; applies the finite-sample conformal quantile; writes test-set intervals; and reports empirical marginal coverage.

The Validator approves the conformal report only when:

- a calibration split exists;
- calibration rows are not used for model fitting;
- empirical coverage is reported;
- exchangeability is stated;
- no unsupported conditional-coverage guarantee is claimed.

## Rationale

Split conformal prediction is a good next milestone because it is simple enough for a reliable demo while adding real uncertainty quantification. It also creates a precise thesis example of how RAG evidence, statistical code, and an agentic Validator prevent overclaiming.

## Consequences

The system now produces conformal artifacts:

- `reports/conformal_demo_metrics.json`
- `reports/conformal_demo_intervals.csv`
- `reports/conformal_demo_summary.md`
- `reports/conformal_demo_validator_report.json`

The current implementation claims marginal coverage only. Future work can compare conformalized quantile regression, locally adaptive conformal methods, and subgroup diagnostics, but those extensions must be documented separately and should not inherit unsupported conditional-coverage language.

## Relation to RAG + Agents Thesis

The workflow demonstrates that an agent can coordinate evidence retrieval, executable statistical calibration, and claim validation. The LLM or report writer may describe the result, but the Validator enforces the calibration and assumption checks.

## Validation or Evidence

- `src/autostats_agent/diagnostics/conformal.py`
- `scripts/demo_conformal_prediction.py`
- `src/autostats_agent/agents/validator.py`
- `tests/test_conformal_demo.py`
- `tests/test_validator_blocks_unsupported_claims.py`
- `data/rag_sources/text/angelopoulos_bates_conformal.md`
- `data/rag_sources/text/cqr.md`
