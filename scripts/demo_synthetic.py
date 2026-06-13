#!/usr/bin/env python
"""Run the AutoStats-Agent synthetic MVP demo."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.orchestration.graph import run_synthetic_workflow


def main() -> int:
    result = run_synthetic_workflow()
    print(f"metrics: {result['metrics_path']}")
    print(f"validator: {result['validator_report_path']}")
    print(f"summary: {result['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
