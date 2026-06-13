"""Generalized regression workflow execution over user-provided datasets."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from autostats_agent.agents.executor import ExecutorAgent
from autostats_agent.agents.librarian import LibrarianAgent
from autostats_agent.agents.software_recommender import SoftwareRecommenderAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.contracts import LibrarianClaim, model_to_dict
from autostats_agent.diagnostics.conformal import finite_sample_quantile, interval_metrics
from autostats_agent.diagnostics.regression import compute_design_matrix_diagnostics, scan_for_leakage
from autostats_agent.diagnostics.validation import cross_validated_rmse, regression_metrics, summarize_model_metrics
from autostats_agent.sandbox.dataset_adapter import inspect_dataset


def run_generalized_regression_workflow(
    *,
    dataset_path: str,
    target: str | None,
    problem_type: str | None = "regression",
    objectives: list[str] | None = None,
    target_coverage: float = 0.9,
    random_seed: int = 42,
    timeout_seconds: int = 180,
    librarian_claim: LibrarianClaim | dict[str, Any] | None = None,
) -> dict[str, Any]:
    executor = ExecutorAgent(timeout_seconds=timeout_seconds)
    claim_payload = model_to_dict(librarian_claim) if librarian_claim is not None else None
    result = executor.run_callable(
        _run_generalized_regression_core,
        dataset_path=dataset_path,
        target=target,
        problem_type=problem_type,
        objectives=objectives or ["prediction"],
        target_coverage=target_coverage,
        random_seed=random_seed,
        librarian_claim_payload=claim_payload,
    )
    if result.error or result.timed_out:
        raise RuntimeError(result.error or "Generalized regression workflow timed out.")
    payload = result.return_value
    payload["sandbox"] = {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "elapsed_seconds": result.elapsed_seconds,
        "timed_out": result.timed_out,
    }
    return payload


def _run_generalized_regression_core(
    *,
    dataset_path: str,
    target: str | None,
    problem_type: str | None,
    objectives: list[str],
    target_coverage: float,
    random_seed: int,
    librarian_claim_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    inspection = inspect_dataset(
        dataset_path,
        target=target,
        problem_type=problem_type,
        objectives=objectives,
    )
    if not inspection.ready:
        return {
            "workflow_ready": False,
            "schema_profile": inspection.schema_profile.to_dict(),
            "clarifications": [item.to_dict() for item in inspection.clarifications],
            "metrics": None,
            "validator_report": None,
        }

    frame = inspection.data_frame.copy()
    if target is None:
        raise ValueError("Target is required after dataset inspection passes.")

    rows_before_drop = int(len(frame))
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    dropped_missing_target_rows = rows_before_drop - int(len(frame))
    schema = inspection.schema_profile
    feature_columns = [
        column
        for column in frame.columns
        if column != target and column in set(schema.numeric_features + schema.categorical_features)
    ]
    if not feature_columns:
        return {
            "workflow_ready": False,
            "schema_profile": schema.to_dict(),
            "clarifications": [
                {
                    "field": "dataset_path",
                    "reason": "No usable predictor columns remain after excluding the target, ID-like columns, and time-like columns.",
                    "question": "Please provide a dataset with at least one usable numeric or categorical predictor column.",
                    "severity": "blocking",
                }
            ],
            "metrics": None,
            "validator_report": None,
        }

    numeric_features = [column for column in schema.numeric_features if column in feature_columns]
    categorical_features = [column for column in schema.categorical_features if column in feature_columns]

    x = frame[feature_columns]
    y = pd.to_numeric(frame[target], errors="raise")
    x_train_cal, x_test, y_train_cal, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_seed,
    )
    x_train, x_cal, y_train, y_cal = train_test_split(
        x_train_cal,
        y_train_cal,
        test_size=0.25,
        random_state=random_seed + 1,
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=random_seed)

    def make_one_hot_encoder():
        try:
            return OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
        except TypeError:  # pragma: no cover - older scikit-learn
            return OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)

    def linear_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_features,
                ),
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", make_one_hot_encoder()),
                        ]
                    ),
                    categorical_features,
                ),
            ],
            remainder="drop",
        )

    def tree_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                    numeric_features,
                ),
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", make_one_hot_encoder()),
                        ]
                    ),
                    categorical_features,
                ),
            ],
            remainder="drop",
        )

    def feature_names_for(preprocessor: ColumnTransformer, width: int) -> list[str]:
        try:
            return [str(name) for name in preprocessor.get_feature_names_out()]
        except Exception:
            return [f"feature_{index}" for index in range(width)]

    def numeric_vif_matrix(x_frame: pd.DataFrame):
        if numeric_features:
            return SimpleImputer(strategy="median").fit_transform(x_frame[numeric_features]), numeric_features
        return None, None

    def evaluate_pipeline_model(
        estimator,
        *,
        model_family: str,
        parameter_metadata: dict[str, Any] | None = None,
        cv_metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        estimator.fit(x_train, y_train)
        latency_seconds = time.perf_counter() - started

        train_pred = estimator.predict(x_train)
        cal_pred = estimator.predict(x_cal)
        test_pred = estimator.predict(x_test)
        q_hat = finite_sample_quantile(np.abs(y_cal.to_numpy() - cal_pred), alpha=1 - target_coverage)
        interval_summary = interval_metrics(y_test.to_numpy(), test_pred - q_hat, test_pred + q_hat)
        summary = summarize_model_metrics(
            regression_metrics(y_train, train_pred),
            regression_metrics(y_test, test_pred),
            cv_metrics or cross_validated_rmse(clone(estimator), x_train, y_train, cv),
        )
        summary.update(
            {
                "model_family": model_family,
                "latency_seconds": float(latency_seconds),
                "target_coverage": float(target_coverage),
                "empirical_coverage": float(interval_summary["empirical_coverage"]),
                "average_interval_width": float(interval_summary["average_interval_width"]),
                "median_interval_width": float(interval_summary["median_interval_width"]),
                "conformal_q_hat": float(q_hat),
                "calibration_size": int(len(x_cal)),
                "test_size": int(len(x_test)),
            }
        )
        if parameter_metadata:
            summary.update(parameter_metadata)
        return summary

    def evaluate_ols() -> tuple[dict[str, Any], dict[str, Any]]:
        preprocessor = linear_preprocessor()
        started = time.perf_counter()
        x_train_design = preprocessor.fit_transform(x_train)
        x_cal_design = preprocessor.transform(x_cal)
        x_test_design = preprocessor.transform(x_test)
        x_train_const = sm.add_constant(x_train_design, has_constant="add")
        x_cal_const = sm.add_constant(x_cal_design, has_constant="add")
        x_test_const = sm.add_constant(x_test_design, has_constant="add")
        ols = sm.OLS(y_train.to_numpy(), x_train_const).fit()
        latency_seconds = time.perf_counter() - started
        names = feature_names_for(preprocessor, x_train_design.shape[1])
        vif_matrix, vif_names = numeric_vif_matrix(x_train)
        diagnostics = compute_design_matrix_diagnostics(
            x_train_design,
            y_train.to_numpy(),
            names,
            vif_matrix=vif_matrix,
            vif_feature_names=vif_names,
        )
        hc3_required = bool(diagnostics["hc3_required"])
        train_pred = ols.predict(x_train_const)
        cal_pred = ols.predict(x_cal_const)
        test_pred = ols.predict(x_test_const)
        q_hat = finite_sample_quantile(np.abs(y_cal.to_numpy() - cal_pred), alpha=1 - target_coverage)
        interval_summary = interval_metrics(y_test.to_numpy(), test_pred - q_hat, test_pred + q_hat)
        summary = summarize_model_metrics(
            regression_metrics(y_train, train_pred),
            regression_metrics(y_test, test_pred),
            cross_validated_rmse(
                Pipeline(
                    steps=[
                        ("preprocessor", linear_preprocessor()),
                        ("model", LinearRegression()),
                    ]
                ),
                x_train,
                y_train,
                cv,
            ),
        )
        summary.update(
            {
                "model_family": "linear_baseline",
                "latency_seconds": float(latency_seconds),
                "target_coverage": float(target_coverage),
                "empirical_coverage": float(interval_summary["empirical_coverage"]),
                "average_interval_width": float(interval_summary["average_interval_width"]),
                "median_interval_width": float(interval_summary["median_interval_width"]),
                "conformal_q_hat": float(q_hat),
                "calibration_size": int(len(x_cal)),
                "test_size": int(len(x_test)),
                "inference_covariance": "HC3" if hc3_required else "classical",
                "hc3_required": hc3_required,
            }
        )
        return summary, diagnostics

    def select_bounded_model(
        builder: Callable[[dict[str, Any]], Any],
        grid: list[dict[str, Any]],
        *,
        model_family: str,
    ) -> dict[str, Any]:
        best_estimator = None
        best_params = None
        best_cv_metrics = None
        best_rmse = None
        for params in grid:
            estimator = builder(params)
            cv_metrics = cross_validated_rmse(estimator, x_train, y_train, cv)
            current_rmse = cv_metrics["cv_rmse_mean"]
            if best_rmse is None or current_rmse < best_rmse:
                best_rmse = current_rmse
                best_estimator = estimator
                best_params = params
                best_cv_metrics = cv_metrics
        if best_estimator is None or best_params is None or best_cv_metrics is None:
            raise RuntimeError("No bounded model candidates were evaluated.")
        return evaluate_pipeline_model(
            best_estimator,
            model_family=model_family,
            parameter_metadata=best_params,
            cv_metrics=best_cv_metrics,
        )

    ridge_model = Pipeline(
        steps=[
            ("preprocessor", linear_preprocessor()),
            ("model", RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5)),
        ]
    )
    lasso_model = Pipeline(
        steps=[
            ("preprocessor", linear_preprocessor()),
            (
                "model",
                LassoCV(
                    alphas=np.logspace(-4, 1, 10),
                    cv=5,
                    random_state=random_seed,
                    max_iter=10000,
                ),
            ),
        ]
    )
    random_forest_grid = [
        {"n_estimators": 160, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 220, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 260, "max_depth": 12, "min_samples_leaf": 4},
    ]
    hist_gradient_boosting_grid = [
        {"max_depth": 3, "learning_rate": 0.05, "max_iter": 240, "min_samples_leaf": 10},
        {"max_depth": 5, "learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 15},
        {"max_depth": 3, "learning_rate": 0.1, "max_iter": 180, "min_samples_leaf": 20},
    ]

    def random_forest_builder(params: dict[str, Any]):
        return Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor()),
                ("model", RandomForestRegressor(random_state=random_seed, n_jobs=1, **params)),
            ]
        )

    def hist_gradient_boosting_builder(params: dict[str, Any]):
        return Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor()),
                ("model", HistGradientBoostingRegressor(random_state=random_seed, **params)),
            ]
        )

    model_metrics: dict[str, dict[str, Any]] = {}
    ols_metrics, diagnostics = evaluate_ols()
    model_metrics["ols"] = ols_metrics
    model_metrics["ridge"] = evaluate_pipeline_model(ridge_model, model_family="linear_regularized")
    model_metrics["ridge"]["alpha"] = float(ridge_model.named_steps["model"].alpha_)
    model_metrics["lasso"] = evaluate_pipeline_model(lasso_model, model_family="linear_regularized")
    model_metrics["lasso"]["alpha"] = float(lasso_model.named_steps["model"].alpha_)
    model_metrics["random_forest"] = select_bounded_model(
        random_forest_builder,
        random_forest_grid,
        model_family="tree_ensemble",
    )
    model_metrics["hist_gradient_boosting"] = select_bounded_model(
        hist_gradient_boosting_builder,
        hist_gradient_boosting_grid,
        model_family="gbdt",
    )

    diagnostics.update(
        {
            "random_seed": random_seed,
            "train_size": int(len(x_train)),
            "calibration_size": int(len(x_cal)),
            "test_size": int(len(x_test)),
            "target": target,
            "feature_columns": feature_columns,
            "numeric_feature_count": int(len(numeric_features)),
            "categorical_feature_count": int(len(categorical_features)),
            "potential_id_columns": list(schema.potential_id_columns),
            "potential_time_columns": list(schema.potential_time_columns),
            "high_missingness_columns": list(schema.high_missingness_columns),
            "high_cardinality_categorical_columns": list(schema.high_cardinality_categorical_columns),
            "rows_dropped_missing_target": int(dropped_missing_target_rows),
            "leakage_features_detected": scan_for_leakage(frame, target),
        }
    )

    recommendation, recommendation_reason = _choose_recommendation(
        model_metrics,
        diagnostics,
        target_coverage=target_coverage,
    )
    leaderboard = _leaderboard_rows(model_metrics, recommendation)

    if librarian_claim_payload is None:
        librarian_claim = LibrarianAgent().investigate(
            "ridge lasso random forest hist gradient boosting heteroscedasticity HC3 conformal prediction intervals",
            top_k=10,
        )
    else:
        librarian_claim = LibrarianClaim(**librarian_claim_payload)

    validator_report = ValidatorAgent().validate(
        final_recommendation=recommendation,
        model_metrics=model_metrics,
        diagnostics=diagnostics,
        librarian_claim=librarian_claim,
    )

    software = SoftwareRecommenderAgent().recommend(
        "prediction",
        method_family=_method_family_for_recommendation(recommendation),
        diagnostics=diagnostics,
    )
    metrics = {
        "dataset": {
            "dataset_path": dataset_path,
            "row_count": int(len(frame)),
            "column_count": int(frame.shape[1]),
            "target": target,
            "problem_type": problem_type,
            "objectives": list(objectives),
            "target_coverage": float(target_coverage),
        },
        "schema_profile": schema.to_dict(),
        "diagnostics": diagnostics,
        "models": model_metrics,
        "leaderboard": leaderboard,
        "recommendation": recommendation,
        "recommendation_reason": recommendation_reason,
        "software_recommendations": [model_to_dict(item) for item in software],
    }
    return {
        "workflow_ready": True,
        "schema_profile": schema.to_dict(),
        "clarifications": [],
        "metrics": metrics,
        "validator_report": model_to_dict(validator_report),
    }


def _choose_recommendation(
    model_metrics: dict[str, dict[str, Any]],
    diagnostics: dict[str, Any],
    *,
    target_coverage: float,
) -> tuple[str, str]:
    stable_candidates = {
        name: metrics
        for name, metrics in model_metrics.items()
        if metrics.get("generalization_gap", 1.0) <= 0.65
    }
    candidates = stable_candidates or model_metrics
    ordered = sorted(
        candidates.items(),
        key=lambda item: (
            item[1]["test_rmse"],
            abs(item[1]["empirical_coverage"] - target_coverage),
            item[1]["average_interval_width"],
            item[1]["latency_seconds"],
        ),
    )
    best_name, best_metrics = ordered[0]

    if diagnostics.get("max_vif", 0.0) > 10 and "ridge" in candidates:
        ridge_metrics = candidates["ridge"]
        if ridge_metrics["test_rmse"] <= best_metrics["test_rmse"] * 1.05:
            return (
                "ridge",
                "Severe multicollinearity favors Ridge; its held-out error is within 5 percent of the best candidate while offering a more stable linear baseline.",
            )

    linear_candidates = {name: metrics for name, metrics in candidates.items() if metrics["model_family"].startswith("linear")}
    if best_name in {"random_forest", "hist_gradient_boosting"} and linear_candidates:
        best_linear_name, best_linear_metrics = min(linear_candidates.items(), key=lambda item: item[1]["test_rmse"])
        improvement = (best_linear_metrics["test_rmse"] - best_metrics["test_rmse"]) / best_linear_metrics["test_rmse"]
        if improvement >= 0.05 and best_metrics["generalization_gap"] <= 0.25:
            return (
                best_name,
                f"{best_name} materially improved held-out RMSE over the best linear baseline ({best_linear_name}) without an excessive generalization gap.",
            )

    return best_name, f"{best_name} achieved the strongest held-out ranking after comparing RMSE, conformal calibration, interval width, and latency."


def _leaderboard_rows(model_metrics: dict[str, dict[str, Any]], recommendation: str) -> list[dict[str, Any]]:
    rows = []
    for name, metrics in sorted(
        model_metrics.items(),
        key=lambda item: (item[1]["test_rmse"], item[1]["average_interval_width"], item[1]["latency_seconds"]),
    ):
        rows.append(
            {
                "model": name,
                "rmse": float(metrics["test_rmse"]),
                "r2": float(metrics["test_r2"]),
                "latency_seconds": float(metrics["latency_seconds"]),
                "empirical_coverage": float(metrics["empirical_coverage"]),
                "average_interval_width": float(metrics["average_interval_width"]),
                "selected": bool(name == recommendation),
            }
        )
    return rows


def _method_family_for_recommendation(recommendation: str) -> str:
    if recommendation in {"ridge", "lasso"}:
        return "regularized_linear_model"
    if recommendation == "ols":
        return "robust_linear_model"
    return "tabular_prediction_baseline"
