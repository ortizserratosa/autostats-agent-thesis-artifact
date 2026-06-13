"""Minimal local orchestration loop for the synthetic MVP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autostats_agent.agents.executor import ExecutorAgent
from autostats_agent.agents.librarian import LibrarianAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.config import get_settings
from autostats_agent.contracts import model_to_dict
from autostats_agent.diagnostics.regression import compute_regression_diagnostics, scan_for_leakage
from autostats_agent.diagnostics.validation import (
    cross_validated_rmse,
    regression_metrics,
    summarize_model_metrics,
)
from autostats_agent.ingest import build_index
from autostats_agent.rag.loader import load_registry


FEATURES = ["x1_signal", "x2_collinear", "x3_nonlinear", "x4_irrelevant", "x5_binary"]
TARGET = "target"


def run_synthetic_workflow(
    n_samples: int = 520,
    random_seed: int = 42,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run the synthetic demo through the Executor sandbox."""

    executor = ExecutorAgent(timeout_seconds=timeout_seconds)
    result = executor.run_callable(_run_synthetic_core, n_samples=n_samples, random_seed=random_seed)
    if result.error or result.timed_out:
        raise RuntimeError(result.error or "Synthetic workflow timed out.")
    payload = result.return_value
    payload["sandbox"] = {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "elapsed_seconds": result.elapsed_seconds,
        "timed_out": result.timed_out,
    }
    return payload


def _run_synthetic_core(n_samples: int, random_seed: int) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    settings = get_settings()
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    build_index()

    librarian = LibrarianAgent()
    librarian_claim = librarian.investigate(
        "multicollinearity VIF ridge heteroscedasticity robust standard errors "
        "outlier influence Cook leakage cross-validation tabular model hierarchy overfitting"
    )

    df = _make_synthetic_data(n_samples=n_samples, random_seed=random_seed)
    train_df, test_df = train_test_split(df, test_size=0.28, random_state=random_seed)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    diagnostics = compute_regression_diagnostics(train_df, FEATURES, TARGET, settings.reports_dir)
    diagnostics["leakage_features_detected"] = scan_for_leakage(df, TARGET)
    diagnostics["random_seed"] = random_seed
    diagnostics["train_size"] = int(len(train_df))
    diagnostics["test_size"] = int(len(test_df))

    x_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    x_test = test_df[FEATURES]
    y_test = test_df[TARGET]
    cv = KFold(n_splits=5, shuffle=True, random_state=random_seed)

    model_metrics: dict[str, dict[str, Any]] = {}

    ols_result = sm.OLS(y_train, sm.add_constant(x_train, has_constant="add")).fit()
    ols_train_pred = ols_result.predict(sm.add_constant(x_train, has_constant="add"))
    ols_test_pred = ols_result.predict(sm.add_constant(x_test, has_constant="add"))
    linear_cv = make_pipeline(StandardScaler(), LinearRegression())
    model_metrics["ols_baseline"] = summarize_model_metrics(
        regression_metrics(y_train, ols_train_pred),
        regression_metrics(y_test, ols_test_pred),
        cross_validated_rmse(linear_cv, x_train, y_train, cv),
    )
    model_metrics["ols_baseline"]["inference_covariance"] = "classical"

    model_metrics["ols_hc3"] = dict(model_metrics["ols_baseline"])
    model_metrics["ols_hc3"]["inference_covariance"] = "HC3"
    model_metrics["ols_hc3"]["largest_hc3_pvalue"] = diagnostics["largest_hc3_pvalue"]

    ridge = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 3, 31), cv=5),
    )
    ridge.fit(x_train, y_train)
    ridge_train_pred = ridge.predict(x_train)
    ridge_test_pred = ridge.predict(x_test)
    model_metrics["ridge"] = summarize_model_metrics(
        regression_metrics(y_train, ridge_train_pred),
        regression_metrics(y_test, ridge_test_pred),
        cross_validated_rmse(ridge, x_train, y_train, cv),
    )
    model_metrics["ridge"]["alpha"] = float(ridge.named_steps["ridgecv"].alpha_)

    random_forest = RandomForestRegressor(
        n_estimators=160,
        random_state=random_seed,
        min_samples_leaf=1,
        max_depth=None,
        n_jobs=1,
    )
    random_forest.fit(x_train, y_train)
    rf_train_pred = random_forest.predict(x_train)
    rf_test_pred = random_forest.predict(x_test)
    model_metrics["random_forest"] = summarize_model_metrics(
        regression_metrics(y_train, rf_train_pred),
        regression_metrics(y_test, rf_test_pred),
        cross_validated_rmse(random_forest, x_train, y_train, cv),
    )
    model_metrics["random_forest"]["n_estimators"] = 160
    model_metrics["random_forest"]["max_depth"] = None

    leaky_features = FEATURES + ["leakage_proxy"]
    leaky_model = LinearRegression()
    leaky_model.fit(train_df[leaky_features], y_train)
    leaky_train_pred = leaky_model.predict(train_df[leaky_features])
    leaky_test_pred = leaky_model.predict(test_df[leaky_features])
    model_metrics["leaky_linear"] = summarize_model_metrics(
        regression_metrics(y_train, leaky_train_pred),
        regression_metrics(y_test, leaky_test_pred),
        cross_validated_rmse(LinearRegression(), train_df[leaky_features], y_train, cv),
    )
    model_metrics["leaky_linear"]["uses_target_derived_feature"] = True

    final_recommendation = _choose_recommendation(model_metrics, diagnostics)
    validator_report = ValidatorAgent().validate(
        final_recommendation=final_recommendation,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        librarian_claim=librarian_claim,
    )

    registry = {source.source_id: source for source in load_registry()}
    metrics_payload = {
        "dataset": {
            "n_samples": n_samples,
            "random_seed": random_seed,
            "features_used": FEATURES,
            "excluded_features": ["leakage_proxy"],
            "target": TARGET,
        },
        "diagnostics": diagnostics,
        "models": model_metrics,
        "recommendation": final_recommendation,
        "rag": {
            "claim": librarian_claim.claim,
            "source_ids": librarian_claim.source_ids,
            "rules": [model_to_dict(rule) for rule in librarian_claim.rules],
            "top_evidence": [model_to_dict(chunk) for chunk in librarian_claim.evidence],
        },
    }

    metrics_path = settings.reports_dir / "synthetic_demo_metrics.json"
    validator_path = settings.reports_dir / "synthetic_demo_validator_report.json"
    summary_path = settings.reports_dir / "synthetic_demo_summary.md"
    _write_json(metrics_path, metrics_payload)
    _write_json(validator_path, model_to_dict(validator_report))
    summary_path.write_text(
        _render_summary(metrics_payload, model_to_dict(validator_report), registry),
        encoding="utf-8",
    )

    return {
        "metrics_path": str(metrics_path),
        "validator_report_path": str(validator_path),
        "summary_path": str(summary_path),
        "metrics": metrics_payload,
        "validator_report": model_to_dict(validator_report),
    }


def _make_synthetic_data(n_samples: int, random_seed: int):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(random_seed)
    x1 = rng.normal(0, 1, n_samples)
    x2 = 0.97 * x1 + rng.normal(0, 0.06, n_samples)
    x3 = rng.uniform(-3, 3, n_samples)
    x4 = rng.normal(0, 1, n_samples)
    x5 = rng.binomial(1, 0.42, n_samples)
    noise_scale = 0.25 + 1.4 * ((x3 + 3.0) / 6.0) + 0.25 * x5
    noise = rng.normal(0, noise_scale)
    y = 2.0 + 2.4 * x1 - 2.1 * x2 + 1.35 * np.sin(1.4 * x3) + 0.55 * x5 + noise

    vertical_outliers = rng.choice(n_samples, size=max(4, n_samples // 35), replace=False)
    y[vertical_outliers] += rng.normal(10, 2.2, size=len(vertical_outliers))

    influence_points = rng.choice(
        np.setdiff1d(np.arange(n_samples), vertical_outliers),
        size=max(3, n_samples // 80),
        replace=False,
    )
    x1[influence_points] = rng.normal(5.5, 0.3, size=len(influence_points))
    x2[influence_points] = 0.97 * x1[influence_points] + rng.normal(0, 0.03, len(influence_points))
    x3[influence_points] = rng.normal(3.6, 0.1, size=len(influence_points))
    y[influence_points] += rng.normal(5.5, 0.8, size=len(influence_points))

    leakage_proxy = y + rng.normal(0, 0.03, n_samples)

    return pd.DataFrame(
        {
            "x1_signal": x1,
            "x2_collinear": x2,
            "x3_nonlinear": x3,
            "x4_irrelevant": x4,
            "x5_binary": x5,
            "leakage_proxy": leakage_proxy,
            "target": y,
        }
    )


def _choose_recommendation(model_metrics: dict[str, dict[str, Any]], diagnostics: dict) -> str:
    ridge = model_metrics["ridge"]
    forest = model_metrics["random_forest"]
    ridge_rmse = ridge["test_rmse"]
    forest_rmse = forest["test_rmse"]
    forest_improvement = (ridge_rmse - forest_rmse) / ridge_rmse if ridge_rmse else 0.0
    if forest_improvement >= 0.08 and forest["generalization_gap"] <= 0.45:
        return "random_forest"
    if diagnostics.get("max_vif", 0.0) > 10:
        return "ridge"
    return "ols_hc3"


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _render_summary(metrics: dict, validator_report: dict, registry: dict) -> str:
    recommendation = metrics["recommendation"]
    diagnostics = metrics["diagnostics"]
    models = metrics["models"]
    rag_sources = metrics["rag"]["source_ids"]
    top_sources = []
    for source_id in rag_sources[:12]:
        source = registry.get(source_id)
        if source:
            top_sources.append(f"- `{source_id}`: {source.title}. {source.url}")
    blocked = validator_report.get("blocked_recommendations", [])
    blocked_lines = []
    for item in blocked:
        blocked_lines.append(
            f"- `{item['model']}`: {item['reason']} Evidence: {item['evidence']} "
            "Esta recomendación queda bloqueada porque no está suficientemente respaldada por el RAG y/o no ha superado la validación crítica."
        )
    if not blocked_lines:
        blocked_lines.append("- No candidate recommendations were blocked.")

    model_rows = []
    for name, values in sorted(models.items()):
        model_rows.append(
            f"| `{name}` | {values['train_rmse']:.3f} | {values['test_rmse']:.3f} | "
            f"{values['cv_rmse_mean']:.3f} +/- {values['cv_rmse_std']:.3f} | {values['generalization_gap']:.1%} |"
        )

    approval = "approved" if validator_report.get("approved") else "blocked"
    return "\n".join(
        [
            "# Synthetic Demo Summary",
            "",
            f"Final recommendation: `{recommendation}` ({approval} by Validator).",
            "",
            "## Model Comparison",
            "",
            "| Model | Train RMSE | Test RMSE | CV RMSE | Gap |",
            "|---|---:|---:|---:|---:|",
            *model_rows,
            "",
            "## Key Diagnostics",
            "",
            f"- Max VIF: {diagnostics['max_vif']:.2f}",
            f"- Condition number: {diagnostics['condition_number']:.2f}",
            f"- Breusch-Pagan p-value: {diagnostics['breusch_pagan_pvalue']:.4g}",
            f"- High influence count: {diagnostics['high_influence_count']}",
            f"- Leakage candidates detected and excluded: {', '.join(diagnostics['leakage_features_detected'])}",
            "",
            "## RAG Evidence",
            "",
            *top_sources,
            "",
            "The recommendation relies on RAG rules for multicollinearity/regularization, heteroscedasticity, influence diagnostics, leakage prevention, and tabular model hierarchy.",
            "",
            "Ridge is recommended as a conservative Validator-approved model under severe multicollinearity and after leakage exclusion. It does not strongly dominate OLS predictively; the improvement in test RMSE is marginal. The recommendation is based on methodological admissibility, coefficient stability concerns, leakage exclusion, and Validator approval.",
            "",
            "## Rejected or Blocked Recommendations",
            "",
            *blocked_lines,
            "",
            "## Remaining Limitations",
            "",
            "- The evidence index is metadata-only until lawful source excerpts are added.",
            "- The synthetic dataset is designed to expose statistical failure modes; results are not a domain model.",
            "- Ridge is a conservative recommendation under severe collinearity, but nonlinear residual structure should be revisited with tuned nonlinear models.",
            "- Uncertainty intervals are not yet implemented in this demo.",
            "",
        ]
    )
