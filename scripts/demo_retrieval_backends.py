#!/usr/bin/env python
"""Compare JSONL lexical retrieval with optional ChromaDB retrieval."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.rag.retrieval_benchmark import run_retrieval_benchmark, write_benchmark_reports


def main() -> int:
    result = run_retrieval_benchmark()
    paths = write_benchmark_reports(result)
    print(f"retrieval_backend_benchmark_json: {paths['json']}")
    print(f"retrieval_backend_benchmark_md: {paths['markdown']}")
    for backend in result["backends"]:
        if not backend["available"]:
            print(f"{backend['backend']} unavailable: {backend['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
