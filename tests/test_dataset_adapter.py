from __future__ import annotations

import pytest


pytest.importorskip("pandas")

import pandas as pd

from autostats_agent.sandbox.dataset_adapter import inspect_dataset


def test_inspect_dataset_infers_schema_from_csv(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "row_id": [f"row-{index}" for index in range(6)],
            "event_date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
                "2026-01-05",
                "2026-01-06",
            ],
            "x_numeric": [1.0, 2.5, 3.0, 4.0, 5.5, 6.0],
            "category": ["a", "b", "a", "c", "b", "a"],
            "mostly_missing": [None, None, 1.0, None, None, None],
            "target": [10.0, 11.0, 12.5, 13.0, 14.0, 15.0],
        }
    )
    dataset_path = tmp_path / "dataset.csv"
    frame.to_csv(dataset_path, index=False)

    result = inspect_dataset(
        dataset_path,
        target="target",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is True
    assert result.schema_profile.row_count == 6
    assert result.schema_profile.column_count == 6
    assert "x_numeric" in result.schema_profile.numeric_features
    assert "category" in result.schema_profile.categorical_features
    assert "row_id" in result.schema_profile.potential_id_columns
    assert "event_date" in result.schema_profile.potential_time_columns
    assert "mostly_missing" in result.schema_profile.high_missingness_columns
    assert result.schema_profile.target_summary["present"] is True


def test_inspect_dataset_flags_high_cardinality_categorical_features(tmp_path) -> None:
    rows = 80
    frame = pd.DataFrame(
        {
            "student_id": [f"stu-{index:04d}" for index in range(rows)],
            "school_name": [f"school_{index % 24:02d}" for index in range(rows)],
            "prior_score": [float(index % 20) for index in range(rows)],
            "final_exam_score": [55.0 + 0.4 * float(index % 20) for index in range(rows)],
        }
    )
    dataset_path = tmp_path / "high_cardinality.csv"
    frame.to_csv(dataset_path, index=False)

    result = inspect_dataset(
        dataset_path,
        target="final_exam_score",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is True
    assert "school_name" in result.schema_profile.high_cardinality_categorical_columns
    assert "student_id" in result.schema_profile.potential_id_columns


def test_inspect_dataset_loads_valid_parquet(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "row_id": [f"row-{index}" for index in range(5)],
            "x_numeric": [1.0, 2.0, 3.0, 4.0, 5.0],
            "segment": ["a", "b", "a", "c", "b"],
            "target": [10.0, 11.5, 12.0, 13.5, 14.0],
        }
    )
    dataset_path = tmp_path / "dataset.parquet"
    frame.to_parquet(dataset_path, index=False)

    result = inspect_dataset(
        dataset_path,
        target="target",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is True
    assert result.file_format == "parquet"
    assert "x_numeric" in result.schema_profile.numeric_features


def test_inspect_dataset_blocks_missing_file() -> None:
    result = inspect_dataset(
        "/tmp/definitely_missing_autostats_dataset.csv",
        target="target",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is False
    assert result.clarifications[0].field == "dataset_path"


def test_inspect_dataset_blocks_unsupported_extension(tmp_path) -> None:
    dataset_path = tmp_path / "dataset.xlsx"
    dataset_path.write_text("placeholder", encoding="utf-8")

    result = inspect_dataset(
        dataset_path,
        target="target",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is False
    assert "Unsupported dataset extension" in result.error


def test_inspect_dataset_blocks_missing_target_column(tmp_path) -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    dataset_path = tmp_path / "dataset.csv"
    frame.to_csv(dataset_path, index=False)

    result = inspect_dataset(
        dataset_path,
        target="missing_target",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is False
    assert result.clarifications[0].field == "target"
    assert "was not found" in result.clarifications[0].reason


def test_inspect_dataset_blocks_ambiguous_regression_target(tmp_path) -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]})
    dataset_path = tmp_path / "dataset.csv"
    frame.to_csv(dataset_path, index=False)

    result = inspect_dataset(
        dataset_path,
        target="target",
        problem_type="regression",
        objectives=["prediction"],
    )

    assert result.ready is False
    assert any(item.field == "objective" for item in result.clarifications)
    assert any("classification" in item.question.lower() for item in result.clarifications)


def test_inspect_dataset_blocks_unsupported_problem_type(tmp_path) -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "target": [4.0, 5.0, 6.0]})
    dataset_path = tmp_path / "dataset.csv"
    frame.to_csv(dataset_path, index=False)

    result = inspect_dataset(
        dataset_path,
        target="target",
        problem_type="classification",
        objectives=["prediction"],
    )

    assert result.ready is False
    assert result.clarifications[0].field == "objective"
