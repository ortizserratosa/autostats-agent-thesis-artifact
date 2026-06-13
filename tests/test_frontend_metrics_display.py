from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"


def _run_presentation_script(expression: str) -> dict:
    node = shutil.which("node")

    assert node is not None, "node must be installed before running frontend presentation tests."

    script = f"""
import {{ describeAnswerValidation, describeExecution }} from './frontend/src/presentation.js';
const result = {expression};
console.log(JSON.stringify(result));
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_frontend_execution_copy_uses_not_computed_instead_of_na() -> None:
    payload = _run_presentation_script(
        "describeExecution({mode: 'recommendation_only', metrics_available: false, metrics_reason: 'This request produced a recommendation-only workflow; no executable model comparison was run.'})"
    )

    assert payload["statusLabel"] == "Recommendation only"
    assert payload["metricsMessage"] == "Predictive metrics: Not computed in this run"
    assert payload["metricsReason"] == "This request produced a recommendation-only workflow; no executable model comparison was run."
    assert "N/A" not in json.dumps(payload)


def test_frontend_answer_validation_copy_exposes_repair_loop_status() -> None:
    payload = _run_presentation_script(
        "describeAnswerValidation({final_answer_source: 'llm_validated', answer_validation_status: 'llm_repair_loop_accepted', llm_attempt_count: 2})"
    )

    assert payload["sourceLabel"] == "Validated local LLM answer"
    assert payload["validationLabel"] == "LLM repair loop accepted after 2 attempts"
    assert payload["attemptLabel"] == "2"


def test_frontend_answer_validation_copy_handles_provider_timeout() -> None:
    payload = _run_presentation_script(
        "describeAnswerValidation({final_answer_source: 'provider_timeout', answer_validation_status: 'provider_timeout', llm_attempt_count: 0})"
    )

    assert payload["sourceLabel"] == "LLM provider timed out"
    assert payload["validationLabel"] == "LLM provider timed out"
    assert payload["attemptLabel"] == "0"


def test_frontend_source_drops_old_fallback_and_na_labels() -> None:
    app_source = (FRONTEND_DIR / "src" / "App.jsx").read_text(encoding="utf-8")
    presentation_source = (FRONTEND_DIR / "src" / "presentation.js").read_text(encoding="utf-8")

    assert "Fallback triggered" not in app_source
    assert "N/A" not in app_source
    assert "Not available" not in presentation_source
    assert "Answer validation" in app_source
    assert "Predictive metrics: Not computed in this run" in presentation_source
    assert "Token usage was not reported by this run" in presentation_source
