from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"


def test_frontend_source_keeps_internal_fallback_controls_out_of_visible_ui() -> None:
    app_source = (FRONTEND_DIR / "src" / "App.jsx").read_text(encoding="utf-8").lower()

    assert "deterministic" not in app_source
    assert "jsonl" not in app_source


def test_frontend_build_succeeds() -> None:
    npm = shutil.which("npm")

    assert npm is not None, "npm must be installed before running the frontend build test."

    result = subprocess.run(
        [npm, "run", "build"],
        cwd=FRONTEND_DIR,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert (FRONTEND_DIR / "dist" / "index.html").exists()