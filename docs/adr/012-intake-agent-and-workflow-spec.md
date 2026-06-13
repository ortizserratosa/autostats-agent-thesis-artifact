# ADR-012: Intake Agent and WorkflowSpec

## Status

Accepted

## Context

AutoStats-Agent needs to start from user requests rather than only from hardcoded demos. The system must understand analytical intent, detect missing critical information, and prevent execution when a workflow is underspecified.

## Alternatives Considered

### Option A: Hardcoded Demo Inputs

Pros:

- Simple and reproducible.
- Easy to test.
- Useful for early statistical validation.

Cons:

- Does not demonstrate user-request-driven agents.
- Hides requirements gathering.
- Weak alignment with agentic workflow claims.

### Option B: Free-Form LLM Planning

Pros:

- Flexible for natural language.
- Can ask rich follow-up questions.
- Useful later for assisted intake.

Cons:

- Harder to test deterministically.
- Risk of inventing fields or bypassing Validator gates.
- Adds provider dependency before the contract is stable.

### Option C: Deterministic Intake Agent Producing WorkflowSpec

Pros:

- Testable and reproducible.
- Produces an explicit JSON contract.
- Can block execution when required fields are missing.
- Keeps later LLM assistance optional and auditable.

Cons:

- Rule-based parsing is limited.
- Some ambiguous requests need manual clarification.
- Does not yet inspect real dataset schemas.

## Decision

Implement a deterministic Intake Agent that turns a natural-language request plus optional dataset/config values into a JSON-serializable `WorkflowSpec`. The `WorkflowSpec` drives runtime execution; ADRs remain thesis-support documentation and are not runtime workflow components.

The initial spec records request, dataset path, target, objectives, problem type, survival/causal/time columns, leakage suspects, ecosystem preference, LLM/source-discovery permissions, required diagnostics, required outputs, missing information, clarification questions, readiness, and target coverage when detected.

## Rationale

The Intake Agent makes the system visibly agentic without becoming uncontrolled. It creates a clean boundary between user intent, retrieval, execution, validation, and reporting. Deterministic behavior allows tests to verify that the system asks for missing targets, survival fields, and causal treatment fields instead of proceeding blindly.

## Consequences

Workflows now start from `WorkflowSpec`. Incomplete workflows write clarification artifacts and stop gracefully. Later milestones can add dataset-schema inspection, richer forms, or optional LLM-assisted intake without changing the core contract.

## Relation to RAG + Agents Thesis

The Intake Agent strengthens the intelligent-agent component: it transforms unstructured user intent into auditable state. RAG retrieval then uses that state to retrieve evidence relevant to the objective and diagnostics.

## Validation or Evidence

- `src/autostats_agent/agents/intake_agent.py`
- `src/autostats_agent/orchestration/workflow_spec.py`
- `scripts/demo_intake_agent.py`
- `scripts/demo_user_workflow.py`
- `tests/test_intake_agent.py`
- `reports/intake_workflow_spec.json`
- `reports/user_workflow_spec.json`
