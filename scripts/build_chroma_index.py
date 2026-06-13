#!/usr/bin/env python
"""Build the optional ChromaDB retrieval index."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.config import get_settings
from autostats_agent.rag.chroma_store import build_chroma_index, load_fallback_chunks


def main() -> int:
    settings = get_settings()
    result = build_chroma_index(load_fallback_chunks())
    path = settings.reports_dir / "chroma_index_build.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"chroma_index_build: {path}")
    if not result.get("available"):
        print(result.get("reason", "ChromaDB backend unavailable."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
