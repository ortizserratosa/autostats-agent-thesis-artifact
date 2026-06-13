#!/usr/bin/env python
"""Demo the constrained LangGraph orchestration prototype."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.orchestration.langgraph_workflow import export_unavailable_state, run_langgraph_workflow


def main() -> int:
    state = run_langgraph_workflow("I want a validated regression recommendation for y", target="target")
    if not state.get("graph_available"):
        paths = export_unavailable_state(state)
        print(state["error"])
        print(f"langgraph_result: {paths['result']}")
        return 0
    paths = state.get("exported_paths", {})
    if not paths:
        paths = export_unavailable_state(json.loads(json.dumps(state, default=str)))
    for name, path in paths.items():
        print(f"langgraph_{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
