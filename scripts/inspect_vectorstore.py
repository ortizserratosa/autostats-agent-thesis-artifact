#!/usr/bin/env python
"""Inspect the local fallback evidence index."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.rag.retriever import Retriever


def main() -> int:
    query = " ".join(sys.argv[1:]) or "multicollinearity VIF ridge"
    for item in Retriever().query(query, top_k=8):
        print(f"{item.score:8.3f}  {item.source_id:32s}  {item.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
