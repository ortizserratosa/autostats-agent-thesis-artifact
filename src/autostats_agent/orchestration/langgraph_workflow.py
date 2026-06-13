"""Constrained LangGraph orchestration prototype."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

from autostats_agent.agents.intake_agent import IntakeAgent
from autostats_agent.agents.librarian import LibrarianAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.config import get_settings
from autostats_agent.contracts import model_to_dict
from autostats_agent.orchestration.graph import run_synthetic_workflow


class WorkflowState(TypedDict, total=False):
    request: str
    target: str | None
    workflow_spec: dict[str, Any]
    evidence: dict[str, Any]
    workflow_result: dict[str, Any]
    validator_report: dict[str, Any]
    report_text: str
    final_review: dict[str, Any]
    graph_available: bool
    error: str | None
    exported_paths: dict[str, str]


def langgraph_available() -> bool:
    try:
        import langgraph  # noqa: F401

        return True
    except Exception:
        return False


def run_langgraph_workflow(request: str, target: str | None = "target") -> WorkflowState:
    """Run a minimal graph if LangGraph is installed; otherwise return a clear unavailable state."""

    if not langgraph_available():
        return {
            "request": request,
            "target": target,
            "graph_available": False,
            "error": "LangGraph is not installed. Install the optional `langgraph` dependency to run this prototype.",
        }

    from langgraph.graph import END, StateGraph  # type: ignore

    graph = StateGraph(WorkflowState)
    graph.add_node("intake", _intake_node)
    graph.add_node("retrieve_evidence", _retrieve_evidence_node)
    graph.add_node("run_workflow_or_demo", _run_workflow_node)
    graph.add_node("validate", _validate_node)
    graph.add_node("write_report", _write_report_node)
    graph.add_node("final_validate", _final_validate_node)
    graph.add_node("export", _export_node)

    graph.set_entry_point("intake")
    graph.add_edge("intake", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "run_workflow_or_demo")
    graph.add_edge("run_workflow_or_demo", "validate")
    graph.add_edge("validate", "write_report")
    graph.add_edge("write_report", "final_validate")
    graph.add_edge("final_validate", "export")
    graph.add_edge("export", END)

    app = graph.compile()
    initial: WorkflowState = {"request": request, "target": target, "graph_available": True, "error": None}
    return app.invoke(initial)


def export_unavailable_state(state: WorkflowState | None = None) -> dict[str, str]:
    settings = get_settings()
    state = state or {
        "graph_available": False,
        "error": "LangGraph is not installed. Install the optional `langgraph` dependency to run this prototype.",
    }
    result_path = settings.reports_dir / "langgraph_workflow_result.json"
    result_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    return {"result": str(result_path)}


def _intake_node(state: WorkflowState) -> WorkflowState:
    spec = IntakeAgent().create_spec(user_request=state["request"], target=state.get("target"))
    return {**state, "workflow_spec": spec.to_dict()}


def _retrieve_evidence_node(state: WorkflowState) -> WorkflowState:
    spec = state["workflow_spec"]
    claim = LibrarianAgent().investigate(
        " ".join([spec["user_request"], " ".join(spec["objective"]), " ".join(spec["required_diagnostics"])]),
        top_k=8,
    )
    evidence = {
        "claim": claim.claim,
        "source_ids": claim.source_ids,
        "rules": [model_to_dict(rule) for rule in claim.rules],
        "top_evidence": [model_to_dict(chunk) for chunk in claim.evidence],
    }
    return {**state, "evidence": evidence}


def _run_workflow_node(state: WorkflowState) -> WorkflowState:
    result = run_synthetic_workflow()
    return {**state, "workflow_result": result}


def _validate_node(state: WorkflowState) -> WorkflowState:
    return {**state, "validator_report": state["workflow_result"]["validator_report"]}


def _write_report_node(state: WorkflowState) -> WorkflowState:
    spec = state["workflow_spec"]
    diagnostics = state["workflow_result"]["metrics"]["diagnostics"]
    report = "\n".join(
        [
            "# LangGraph Workflow Prototype",
            "",
            f"Request: {spec['user_request']}",
            f"Objectives: {', '.join(spec['objective'])}",
            f"Max VIF: {diagnostics['max_vif']:.2f}",
            f"Validator approved: {state['validator_report'].get('approved')}",
            "",
            "This constrained graph uses explicit state transitions; it is not an uncontrolled autonomous agent.",
        ]
    )
    return {**state, "report_text": report}


def _final_validate_node(state: WorkflowState) -> WorkflowState:
    review = ValidatorAgent().review_report_claims(
        state["report_text"],
        retrieved_source_ids=state["evidence"]["source_ids"],
        validator_approved=state["validator_report"].get("approved", False),
    )
    return {**state, "final_review": review}


def _export_node(state: WorkflowState) -> WorkflowState:
    settings = get_settings()
    result_path = settings.reports_dir / "langgraph_workflow_result.json"
    summary_path = settings.reports_dir / "langgraph_workflow_summary.md"
    result_path.write_text(json.dumps(_jsonable(state), indent=2, sort_keys=True), encoding="utf-8")
    summary_path.write_text(state["report_text"], encoding="utf-8")
    return {**state, "exported_paths": {"result": str(result_path), "summary": str(summary_path)}}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
