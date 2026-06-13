#!/usr/bin/env python
"""Demo deterministic objective classification and software recommendations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.objective_classifier import ObjectiveClassifierAgent
from autostats_agent.agents.software_recommender import SoftwareRecommenderAgent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", nargs="*", default=["predict tabular regression with severe multicollinearity"])
    args = parser.parse_args()
    request = " ".join(args.request)
    classification = ObjectiveClassifierAgent().classify(request)
    recommendations = SoftwareRecommenderAgent().recommend(classification)
    payload = {
        "request": request,
        "classification": classification.model_dump(),
        "software_recommendations": [item.model_dump() for item in recommendations],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
