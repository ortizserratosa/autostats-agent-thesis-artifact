#!/usr/bin/env python
"""Demo the deterministic Intake Agent and WorkflowSpec contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.intake_agent import IntakeAgent
from autostats_agent.config import get_settings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--target")
    parser.add_argument("--time-column")
    parser.add_argument("--event-column")
    parser.add_argument("--treatment-column")
    parser.add_argument("--group-column")
    parser.add_argument("--preferred-ecosystem", default="python")
    parser.add_argument("--allow-external-llm", action="store_true")
    parser.add_argument("--allow-source-discovery", action="store_true")
    args = parser.parse_args()

    spec = IntakeAgent().create_spec(
        user_request=args.request,
        dataset_path=args.dataset,
        target=args.target,
        time_column=args.time_column,
        event_column=args.event_column,
        treatment_column=args.treatment_column,
        group_column=args.group_column,
        preferred_ecosystem=args.preferred_ecosystem,
        allow_external_llm=args.allow_external_llm,
        allow_source_discovery=args.allow_source_discovery,
    )

    settings = get_settings()
    spec_path = settings.reports_dir / "intake_workflow_spec.json"
    questions_path = settings.reports_dir / "intake_clarification_questions.json"
    spec.write_json(spec_path)
    questions_path.write_text(
        json.dumps(
            {
                "workflow_id": spec.workflow_id,
                "workflow_ready": spec.workflow_ready,
                "missing_information": spec.missing_information,
                "clarification_questions": spec.clarification_questions,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"workflow_spec: {spec_path}")
    print(f"clarification_questions: {questions_path}")
    if not spec.workflow_ready:
        print("Workflow is incomplete; answer clarification questions before execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
