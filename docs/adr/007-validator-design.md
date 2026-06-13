# ADR-007: Validator Design

## Status

Accepted

## Context

AutoStats-Agent's central safety requirement is that no modeling recommendation can be final unless it is supported by evidence and approved by a critical Validator. The Validator must detect leakage, statistical assumption failures, unsupported claims, and model complexity that is not justified by validation evidence.

## Alternatives Considered

### Option A: LLM-as-Judge Only

Pros:

- Flexible critique in natural language.
- Can detect nuanced methodological problems.
- Easy to extend by prompting.

Cons:

- Non-deterministic and provider-dependent.
- Can hallucinate or miss numerical failures.
- Weak final authority for scientific reproducibility.

### Option B: Deterministic Rules Only

Pros:

- Reproducible and testable.
- Directly tied to metrics and diagnostics.
- Clear final authority.

Cons:

- Less flexible for unexpected methodological issues.
- Rules need ongoing expansion.
- May miss subtle textual unsupported claims without additional checks.

### Option C: Hybrid Validator

Pros:

- Deterministic rules provide final gatekeeping.
- Optional LLM review can add secondary critique.
- Keeps numerical diagnostics and textual report review separate.

Cons:

- More implementation complexity.
- Requires clear hierarchy between deterministic and LLM review.
- LLM review still needs unsupported-claim detection.

### Option D: Human-in-the-Loop Validation

Pros:

- Strongest option for high-stakes scientific decisions.
- Can judge context and domain assumptions.
- Useful for future thesis extensions.

Cons:

- Not automatic.
- Harder to test in CI.
- Requires UI or workflow support not present in the MVP.

## Decision

Use a deterministic Validator as the final gatekeeper, with optional LLM review as secondary critique only.

## Rationale

The project prioritizes reproducibility and statistical defensibility. Deterministic rules can directly block recommendations based on VIF, heteroscedasticity tests, leakage scans, influence diagnostics, overfitting gaps, missing RAG support, and unsupported report claims. LLMs may help critique but may not approve final recommendations.

## Consequences

This design makes final approval auditable and testable. It also means the Validator must be extended as the project adds conformal prediction, survival analysis, causal inference, calibration, and time-series workflows. Human-in-the-loop review remains a future extension for high-stakes contexts.

## Relation to RAG + Agents Thesis

The Validator is the key bridge between RAG and agents: it checks that agent-generated recommendations remain evidence-supported and statistically safe. This directly studies how intelligent agents can constrain LLM behavior and tool outputs.

## Validation or Evidence

- Synthetic demo blocks a leaky model.
- Classical OLS inference is blocked under heteroscedasticity.
- OLS coefficient interpretation is blocked under severe multicollinearity with max VIF about 359.77.
- Unqualified OLS is blocked due to influence points.
- Random Forest is blocked due to about 66% generalization gap.
- Ridge is approved conservatively, not because it clearly dominates OLS predictively.
- `tests/test_validator_blocks_unsupported_claims.py`.
- `reports/synthetic_demo_validator_report.json`.
