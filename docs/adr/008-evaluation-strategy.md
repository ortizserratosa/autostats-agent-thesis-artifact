# ADR-008: Evaluation Strategy

## Status

Accepted

## Context

The system must be evaluated as both software and a research prototype. It needs tests for code correctness, retrieval faithfulness, diagnostic behavior, Validator blocking, LLM metadata, and end-to-end artifact generation.

## Alternatives Considered

### Option A: Unit Tests Only

Pros:

- Fast and simple.
- Good for pure functions and contracts.
- Easy to run locally.

Cons:

- Does not validate retrieval behavior.
- Does not prove demos produce coherent artifacts.
- Insufficient for thesis claims about RAG-agent integration.

### Option B: Retrieval-Faithfulness Tests

Pros:

- Verify that key questions retrieve appropriate sources and rules.
- Directly evaluates the evidence layer.
- Helps tune chunking, metadata, and retrieval backends.

Cons:

- Requires curated query expectations.
- Can become brittle if registry source IDs change.
- Does not evaluate statistical diagnostics alone.

### Option C: Diagnostic Correctness Tests

Pros:

- Ensures statistical failure modes are detected.
- Validates synthetic data design.
- Supports scientific defensibility.

Cons:

- Synthetic thresholds may need maintenance.
- Does not test report quality by itself.
- Domain-specific diagnostics need separate test cases.

### Option D: Model Performance Metrics

Pros:

- Necessary for prediction-oriented recommendations.
- Captures train/test and cross-validation behavior.
- Makes overfitting observable.

Cons:

- Metrics alone can encourage overclaiming.
- Does not validate inference assumptions.
- Requires Validator interpretation.

### Option E: LLM Output Validation

Pros:

- Captures metadata, provider availability, and unsupported claims.
- Tests hallucination mitigation mechanisms.
- Supports thesis discussion of LLM risks.

Cons:

- True provider calls are environment-dependent.
- Automated text validation is incomplete.
- Needs deterministic fallback for CI.

### Option F: End-to-End Demo Artifacts

Pros:

- Demonstrates integrated workflow behavior.
- Produces thesis-ready examples.
- Verifies reports, metrics, evidence, and validation gates together.

Cons:

- Slower than unit tests.
- May be less granular for debugging.
- Artifact outputs must be kept honest and reproducible.

### Option G: Coverage and Uncertainty Workflow Tests

Pros:

- Verifies that conformal intervals use a real calibration split.
- Separates marginal empirical coverage from unsupported conditional-coverage claims.
- Produces thesis-ready uncertainty artifacts instead of only point-estimate metrics.

Cons:

- Coverage is sample-dependent and must be interpreted with finite-sample caveats.
- Requires explicit assumptions such as exchangeability.
- Does not replace domain-specific uncertainty validation.

## Decision

Use layered evaluation: unit tests, compile checks, deterministic synthetic demos, intake tests, source-policy tests, retrieval-faithfulness tests, retrieval-backend benchmark tests, Validator blocking tests, LLM metadata checks, unsupported-claim checks, conformal coverage artifact checks, and end-to-end report artifacts.

## Rationale

No single evaluation layer is sufficient. The system combines RAG, agents, code execution, statistics, and optional LLMs. Layered evaluation provides coverage for software correctness, retrieval behavior, statistical diagnostics, and claim safety.

## Consequences

The current suite is strong enough for MVP validation but should expand with more retrieval queries, source-ingestion tests, dense retrieval comparisons, survival workflows, calibrated classification, and LLM citation-faithfulness tests.

## Relation to RAG + Agents Thesis

This evaluation strategy makes the thesis technical and empirical. It supports claims about how RAG and agents interact by producing repeatable tests and artifacts rather than relying on qualitative demos alone.

## Validation or Evidence

- `.venv/bin/python -m pytest -q` currently passes 79 tests.
- `tests/test_retrieval_faithfulness.py`.
- `tests/test_retrieval_backends.py`.
- `tests/test_intake_agent.py`.
- `tests/test_source_policy.py`.
- `tests/test_synthetic_workflow.py`.
- `tests/test_conformal_demo.py`.
- `tests/test_llm_metadata.py`.
- `tests/test_validator_blocks_unsupported_claims.py`.
- 41 ingested text notes are present.
- End-to-end reports are generated under `reports/`.
