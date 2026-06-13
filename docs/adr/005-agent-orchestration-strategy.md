# ADR-005: Agent Orchestration Strategy

## Status

Accepted

## Context

AutoStats-Agent needs intelligent-agent behavior without losing reproducibility, auditability, or deterministic validation. The system has multiple responsibilities: intake and requirements capture, objective classification, evidence retrieval, analysis execution, software recommendation, report drafting, and unsafe-claim blocking.

## Alternatives Considered

### Option A: Custom Local Loop

Pros:

- Transparent control flow.
- Easy to test with standard unit and integration tests.
- Keeps deterministic execution as the default.
- Makes agent boundaries explicit without framework indirection.

Cons:

- Less expressive for complex graph branching.
- Manual state passing and workflow composition.
- No built-in persistence, retries, or human checkpoints.

### Option B: LangGraph

Pros:

- Strong fit for stateful, typed, multi-step workflows.
- Supports explicit graph edges, conditional transitions, and future checkpoints.
- Good candidate for a thesis comparison prototype.
- Makes state transitions easier to compare against the local deterministic baseline.

Cons:

- Adds framework complexity before all scientific contracts are stable.
- More difficult to debug if statistical validation logic changes frequently.
- Requires additional tests to ensure graph behavior matches deterministic expectations.

### Option C: CrewAI

Pros:

- Natural role-agent abstraction.
- Useful for demonstrating multi-agent collaboration.
- Can support richer prompt-based agent personas.

Cons:

- More LLM-centric than the current deterministic workflow.
- Risk of hiding critical validation logic inside prompts.
- Less aligned with strict artifact and schema control.

### Option D: LangChain Agents

Pros:

- Mature tool-use ecosystem.
- Easy integration with retrievers and LLM calls.
- Useful for external API orchestration later.

Cons:

- General-purpose agent abstraction may be too broad for statistical gating.
- LLM tool-choice behavior is harder to make reproducible.
- Additional dependency surface for a local-first MVP.
- Less appropriate as the first graph implementation because AutoStats-Agent needs explicit Validator gates, state schemas, and reproducible transitions rather than open-ended autonomous tool use.

### Option E: AutoGen-Style Multi-Agent Conversation

Pros:

- Useful for studying agent debate, critique, and refinement.
- Can model Librarian, Executor, Validator, and Writer as conversational roles.
- Interesting research comparison for agent coordination.

Cons:

- Conversation traces can be less deterministic than explicit function calls.
- Harder to enforce "Validator final authority" without additional guards.
- Higher token and runtime cost.

## Decision

The local loop remains the deterministic baseline. LangGraph becomes the experimental graph-based orchestration layer. LangChain Agents are considered but not selected as the first graph implementation because the MVP requires strong Validator gates, explicit state, and reproducible transitions rather than open-ended autonomous tool use.

CrewAI and AutoGen-style multi-agent conversation remain useful future comparison points, but they are not selected for this milestone because the current research prototype prioritizes constrained state transitions and auditable artifacts.

## Rationale

The local loop lets AutoStats-Agent demonstrate intelligent-agent decomposition while preserving deterministic validation. The LangGraph prototype adds a graph-native comparison without replacing the baseline. Each agent has a clear responsibility: the Intake Agent builds a `WorkflowSpec`, the Librarian retrieves evidence, the Executor runs analysis, the Validator blocks unsafe claims, the Objective Classifier determines the task, the Software Recommender maps methods to Python/R tools, and the Scientific Writer drafts reports without approval authority.

## Consequences

The current architecture remains easy to explain and test. The LangGraph prototype is optional and constrained: if `langgraph` is unavailable, it writes a clear unavailable-state artifact. If installed, it runs explicit graph states for intake, evidence retrieval, workflow execution, validation, report writing, final validation, and export.

## Relation to RAG + Agents Thesis

This decision supports the intelligent-agent half of the thesis by making role boundaries explicit and measurable. It also creates a clean comparison between a deterministic local loop and graph-based orchestration without adopting uncontrolled autonomous agents.

## Validation or Evidence

- Agent modules under `src/autostats_agent/agents/`.
- `src/autostats_agent/orchestration/graph.py`.
- `src/autostats_agent/orchestration/workflow.py`.
- `src/autostats_agent/orchestration/langgraph_workflow.py`.
- `src/autostats_agent/orchestration/workflow_spec.py`.
- `.venv/bin/python scripts/demo_objective_workflow.py` runs objective-dependent coordination.
- `.venv/bin/python scripts/demo_langgraph_workflow.py` writes a graceful unavailable artifact when `langgraph` is not installed.
- `.venv/bin/python -m pytest -q` currently passes 79 tests.
