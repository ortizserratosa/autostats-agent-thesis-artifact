# ADR-001: System Architecture

## Status

Accepted

## Context

AutoStats-Agent must demonstrate how evidence retrieval, statistical diagnostics, agent roles, software recommendations, optional LLM drafting, and deterministic validation can cooperate in a reproducible research prototype. The architecture must also be explainable in a technical master's thesis about integrating RAG and intelligent agents.

## Alternatives Considered

### Option A: Monolithic Script

Pros:

- Fastest path to a runnable demo.
- Minimal framework and packaging overhead.
- Easy to execute in a local environment.

Cons:

- Blurs retrieval, modeling, validation, and reporting responsibilities.
- Makes agent boundaries hard to evaluate.
- Weak thesis value because architectural trade-offs are implicit.

### Option B: Modular Local Control Loop

Pros:

- Keeps explicit modules for Librarian, Executor, Validator, Objective Classifier, Software Recommender, and Scientific Writer.
- Remains inspectable, testable, and reproducible without external services.
- Preserves clear contracts for later graph orchestration.

Cons:

- Does not yet exercise a production agent framework.
- Coordination logic must be maintained locally.
- Long-running or asynchronous workflows are less natural.

### Option C: Full LangGraph Implementation

Pros:

- Natural representation of stateful, multi-step agent workflows.
- Strong fit for explicit graph transitions and future human-in-the-loop checkpoints.
- Useful comparison point for thesis work on agent orchestration.

Cons:

- Adds framework complexity before contracts are stable.
- Harder to debug while the scientific contracts are still changing.
- Raises the cost of simple deterministic tests.

### Option D: CrewAI-Style Role Agents

Pros:

- Directly models roles such as researcher, programmer, critic, and writer.
- Useful for demonstrating collaborative multi-agent patterns.
- Can support richer role prompts later.

Cons:

- More prompt-centric than contract-centric.
- Deterministic validation and artifact generation may become harder to audit.
- Adds dependency and orchestration assumptions not needed for the MVP.

### Option E: LangChain Agents

Pros:

- Mature ecosystem for tools, retrievers, and LLM calls.
- Useful for integrating external APIs later.
- Good educational comparison for agent tool use.

Cons:

- General-purpose agent abstractions may obscure the scientific gating logic.
- LLM-first execution can conflict with the project's deterministic default.
- More moving parts than needed for the current evidence and diagnostics flow.

## Decision

Use a modular local control loop with explicit agent boundaries now, while keeping LangGraph on the roadmap once contracts and evaluation criteria stabilize.

## Rationale

The local control loop is the best fit for the current MVP because it makes the system easy to inspect, test, and explain. It keeps the thesis-relevant architecture visible without requiring the project to solve framework integration before the scientific contracts are credible. The architecture already separates evidence retrieval, code execution, validation, objective classification, software recommendation, and report drafting, which is sufficient for studying RAG-agent integration at the prototype stage.

## Consequences

This enables deterministic offline execution, clear tests, reproducible reports, and explicit validation gates. The limitation is that the project does not yet demonstrate graph-native features such as conditional node transitions, persistence, retries, or human checkpoints. A future LangGraph migration should be implemented as a comparison prototype rather than a replacement done before evaluation criteria are stable.

## Relation to RAG + Agents Thesis

This decision exposes the central thesis question in a controlled way: RAG provides evidence, agents coordinate specialized responsibilities, and a Validator controls final claims. Because the orchestration is local and explicit, the thesis can analyze each agent boundary and later compare it with graph frameworks.

## Validation or Evidence

- `src/autostats_agent/agents/librarian.py`
- `src/autostats_agent/agents/executor.py`
- `src/autostats_agent/agents/validator.py`
- `src/autostats_agent/agents/objective_classifier.py`
- `src/autostats_agent/agents/software_recommender.py`
- `src/autostats_agent/agents/scientific_writer.py`
- `.venv/bin/python -m pytest -q` currently passes 79 tests.
- `.venv/bin/python scripts/demo_synthetic.py` generated validated artifacts.
