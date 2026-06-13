from __future__ import annotations

from autostats_agent.orchestration.langgraph_workflow import run_langgraph_workflow


def test_langgraph_workflow_gracefully_reports_missing_dependency() -> None:
    state = run_langgraph_workflow("I want a validated regression recommendation for y", target="target")
    assert "graph_available" in state
    if state["graph_available"]:
        assert state["workflow_spec"]["workflow_ready"] is True
        assert "validator_report" in state
    else:
        assert "LangGraph is not installed" in (state["error"] or "")
