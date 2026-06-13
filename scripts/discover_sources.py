#!/usr/bin/env python
"""Query controlled metadata discovery providers for candidate evidence sources."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.evidence.discovery import discover_sources


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Search string for metadata discovery providers.")
    parser.add_argument("--limit", type=int, default=5, help="Maximum candidates per provider.")
    parser.add_argument("--no-unpaywall", action="store_true", help="Skip DOI enrichment via Unpaywall.")
    args = parser.parse_args()

    result = discover_sources(args.query, limit=args.limit, include_unpaywall=not args.no_unpaywall)
    print(json.dumps(result.model_dump(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())