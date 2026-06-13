"""Dataset loading and schema inspection for generalized workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


HIGH_MISSINGNESS_THRESHOLD = 0.35
HIGH_CARDINALITY_CATEGORY_THRESHOLD = 20
HIGH_CARDINALITY_CATEGORY_RATIO = 0.10
ID_UNIQUENESS_THRESHOLD = 0.98
ID_NAME_MARKERS = ("id", "uuid", "identifier", "key")
TIME_NAME_MARKERS = ("date", "time", "timestamp", "datetime")


@dataclass(frozen=True)
class ClarificationPrompt:
    field: str
    reason: str
    question: str
    severity: str = "blocking"

    def to_dict(self) -> dict[str, str]:
        return {
            "field": self.field,
            "reason": self.reason,
            "question": self.question,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    dtype: str
    inferred_role: str
    missing_fraction: float
    unique_count: int
    example_values: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "inferred_role": self.inferred_role,
            "missing_fraction": self.missing_fraction,
            "unique_count": self.unique_count,
            "example_values": list(self.example_values),
        }


@dataclass(frozen=True)
class SchemaProfile:
    row_count: int
    column_count: int
    numeric_features: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)
    potential_id_columns: list[str] = field(default_factory=list)
    potential_time_columns: list[str] = field(default_factory=list)
    high_missingness_columns: list[str] = field(default_factory=list)
    high_cardinality_categorical_columns: list[str] = field(default_factory=list)
    columns: list[ColumnProfile] = field(default_factory=list)
    target_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "potential_id_columns": list(self.potential_id_columns),
            "potential_time_columns": list(self.potential_time_columns),
            "high_missingness_columns": list(self.high_missingness_columns),
            "high_cardinality_categorical_columns": list(self.high_cardinality_categorical_columns),
            "columns": [column.to_dict() for column in self.columns],
            "target_summary": dict(self.target_summary),
        }


@dataclass
class DatasetInspection:
    dataset_path: str
    file_format: str | None
    schema_profile: SchemaProfile
    clarifications: list[ClarificationPrompt] = field(default_factory=list)
    ready: bool = False
    error: str | None = None
    data_frame: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_path": self.dataset_path,
            "file_format": self.file_format,
            "ready": self.ready,
            "error": self.error,
            "schema_profile": self.schema_profile.to_dict(),
            "clarifications": [item.to_dict() for item in self.clarifications],
        }


def load_dataset_frame(dataset_path: str | Path):
    import pandas as pd

    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path was not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        try:
            return pd.read_parquet(path)
        except Exception as exc:  # pragma: no cover - engine-specific path
            raise RuntimeError(
                "Parquet support requires a pandas parquet engine such as pyarrow or fastparquet."
            ) from exc
    raise ValueError(f"Unsupported dataset extension: {suffix or '<none>'}")


def inspect_dataset(
    dataset_path: str | Path,
    *,
    target: str | None,
    problem_type: str | None,
    objectives: list[str] | None = None,
    high_missingness_threshold: float = HIGH_MISSINGNESS_THRESHOLD,
) -> DatasetInspection:
    path = Path(dataset_path)
    file_format = path.suffix.lower().lstrip(".") or None
    objectives = objectives or []

    try:
        frame = load_dataset_frame(path)
    except FileNotFoundError:
        prompt = ClarificationPrompt(
            field="dataset_path",
            reason=f"Dataset path was not found: {path}",
            question="Which dataset should be used? Please provide a local .csv or .parquet path.",
        )
        return DatasetInspection(
            dataset_path=str(path),
            file_format=file_format,
            schema_profile=_empty_schema(target),
            clarifications=[prompt],
            error=prompt.reason,
        )
    except ValueError as exc:
        prompt = ClarificationPrompt(
            field="dataset_path",
            reason=str(exc),
            question="Please provide a local .csv or .parquet dataset.",
        )
        return DatasetInspection(
            dataset_path=str(path),
            file_format=file_format,
            schema_profile=_empty_schema(target),
            clarifications=[prompt],
            error=str(exc),
        )
    except RuntimeError as exc:
        prompt = ClarificationPrompt(
            field="dataset_path",
            reason=str(exc),
            question="Install parquet support or provide the dataset as CSV.",
        )
        return DatasetInspection(
            dataset_path=str(path),
            file_format=file_format,
            schema_profile=_empty_schema(target),
            clarifications=[prompt],
            error=str(exc),
        )

    schema_profile = _schema_profile(frame, target=target, high_missingness_threshold=high_missingness_threshold)
    clarifications = _validate_against_workflow(
        frame,
        target=target,
        problem_type=problem_type,
        objectives=objectives,
        schema_profile=schema_profile,
    )
    return DatasetInspection(
        dataset_path=str(path),
        file_format=file_format,
        schema_profile=schema_profile,
        clarifications=clarifications,
        ready=not clarifications,
        data_frame=frame,
    )


def _empty_schema(target: str | None) -> SchemaProfile:
    return SchemaProfile(
        row_count=0,
        column_count=0,
        target_summary={
            "target": target,
            "present": False,
        },
    )


def _schema_profile(frame, *, target: str | None, high_missingness_threshold: float) -> SchemaProfile:
    row_count = int(len(frame))
    column_names = list(frame.columns)
    potential_id_columns = [column for column in column_names if _is_id_column(column, frame[column], row_count)]
    potential_time_columns = [column for column in column_names if _is_time_column(column, frame[column])]
    columns = [_column_profile(column, frame[column], row_count) for column in column_names]

    excluded = set(potential_id_columns) | set(potential_time_columns)
    if target:
        excluded.add(target)

    numeric_features = [
        column
        for column in column_names
        if column not in excluded and _column_role(column, frame[column], row_count) == "numeric"
    ]
    categorical_features = [
        column
        for column in column_names
        if column not in excluded and _column_role(column, frame[column], row_count) in {"categorical", "boolean"}
    ]
    high_missingness_columns = [
        column
        for column in column_names
        if float(frame[column].isna().mean()) >= high_missingness_threshold
    ]
    high_cardinality_categorical_columns = [
        column
        for column in categorical_features
        if _is_high_cardinality_categorical(frame[column], row_count)
    ]

    target_summary = {
        "target": target,
        "present": bool(target and target in frame.columns),
    }
    if target and target in frame.columns:
        series = frame[target]
        target_summary.update(
            {
                "dtype": str(series.dtype),
                "missing_fraction": float(series.isna().mean()),
                "unique_count": int(series.nunique(dropna=True)),
                "is_numeric": _is_numeric_series(series),
            }
        )

    return SchemaProfile(
        row_count=row_count,
        column_count=int(len(frame.columns)),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        potential_id_columns=potential_id_columns,
        potential_time_columns=potential_time_columns,
        high_missingness_columns=high_missingness_columns,
        high_cardinality_categorical_columns=high_cardinality_categorical_columns,
        columns=columns,
        target_summary=target_summary,
    )


def _validate_against_workflow(frame, *, target: str | None, problem_type: str | None, objectives: list[str], schema_profile: SchemaProfile) -> list[ClarificationPrompt]:
    clarifications: list[ClarificationPrompt] = []
    supported_problem_types = {None, "regression"}
    if problem_type not in supported_problem_types:
        clarifications.append(
            ClarificationPrompt(
                field="objective",
                reason=(
                    f"Current automated executor supports regression workflows only; received problem_type={problem_type!r}."
                ),
                question="Should this task be reframed as regression, or should execution stop for manual review?",
            )
        )

    if schema_profile.row_count == 0 or schema_profile.column_count == 0:
        clarifications.append(
            ClarificationPrompt(
                field="dataset_path",
                reason="Dataset is empty or has no readable columns.",
                question="Please provide a non-empty CSV or Parquet dataset with tabular columns.",
            )
        )
        return clarifications

    if target is None:
        clarifications.append(
            ClarificationPrompt(
                field="target",
                reason="A target column is required for automated modeling.",
                question="Which column should be used as the prediction target?",
            )
        )
        return clarifications

    if target not in frame.columns:
        clarifications.append(
            ClarificationPrompt(
                field="target",
                reason=f"Target column '{target}' was not found in the dataset.",
                question="Which column should be used as the prediction target?",
            )
        )
        return clarifications

    series = frame[target]
    missing_fraction = float(series.isna().mean())
    if missing_fraction >= HIGH_MISSINGNESS_THRESHOLD:
        clarifications.append(
            ClarificationPrompt(
                field="target",
                reason=(
                    f"Target column '{target}' has high missingness ({missing_fraction:.1%}), which blocks reliable automated modeling."
                ),
                question="Should missing target rows be removed, imputed manually, or should a different target be used?",
            )
        )

    if problem_type == "regression":
        if not _is_numeric_series(series):
            clarifications.append(
                ClarificationPrompt(
                    field="objective",
                    reason=f"Target column '{target}' is non-numeric, which is incompatible with the regression executor.",
                    question="Should this workflow be treated as classification, or which numeric target should be modeled?",
                )
            )
        elif _looks_classification_like(series):
            clarifications.append(
                ClarificationPrompt(
                    field="objective",
                    reason=(
                        f"Target column '{target}' has only {int(series.nunique(dropna=True))} distinct values and may represent classes rather than a continuous response."
                    ),
                    question="Should this task be treated as classification instead of regression?",
                )
            )

    if "time_series" in objectives and not schema_profile.potential_time_columns:
        clarifications.append(
            ClarificationPrompt(
                field="time_column",
                reason="The request mentions a time-series objective, but no time/date column was inferred.",
                question="Which column should define the time ordering for this workflow?",
            )
        )

    return clarifications


def _column_profile(name: str, series, row_count: int) -> ColumnProfile:
    values = series.dropna().head(3).tolist()
    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        inferred_role=_column_role(name, series, row_count),
        missing_fraction=float(series.isna().mean()),
        unique_count=int(series.nunique(dropna=True)),
        example_values=[str(value) for value in values],
    )


def _column_role(name: str, series, row_count: int) -> str:
    if _is_time_column(name, series):
        return "time"
    if _is_id_column(name, series, row_count):
        return "id"
    if _is_boolean_series(series):
        return "boolean"
    if _is_numeric_series(series):
        return "numeric"
    return "categorical"


def _is_id_column(name: str, series, row_count: int) -> bool:
    lower_name = name.lower()
    non_null = series.dropna()
    if non_null.empty:
        return False
    if _is_time_column(name, series):
        return False
    unique_ratio = float(non_null.nunique(dropna=True)) / float(len(non_null))
    name_marker = any(marker in lower_name for marker in ID_NAME_MARKERS)
    if not (_is_string_like_series(series) or _is_integer_like_series(series)):
        return False
    if _is_integer_like_series(series) and not name_marker:
        return False
    if name_marker and unique_ratio >= 0.9:
        return True
    return len(non_null) == row_count and unique_ratio >= ID_UNIQUENESS_THRESHOLD and not _is_boolean_series(series)


def _is_time_column(name: str, series) -> bool:
    import pandas as pd
    import warnings

    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if _is_numeric_series(series):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    sample = non_null.astype(str).head(200)
    if sample.empty:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(sample, errors="coerce")
    parsed_fraction = float(parsed.notna().mean())
    if parsed_fraction >= 0.95:
        return True
    lower_name = name.lower()
    return parsed_fraction >= 0.6 and any(marker in lower_name for marker in TIME_NAME_MARKERS)


def _looks_classification_like(series) -> bool:
    import pandas as pd

    non_null = series.dropna()
    unique_count = int(non_null.nunique(dropna=True))
    if unique_count <= 2:
        return True
    if pd.api.types.is_integer_dtype(non_null) and unique_count <= 5:
        return True
    return False


def _is_high_cardinality_categorical(series, row_count: int) -> bool:
    non_null = series.dropna()
    if non_null.empty or row_count <= 0:
        return False
    unique_count = int(non_null.nunique(dropna=True))
    unique_ratio = unique_count / float(row_count)
    return unique_count >= HIGH_CARDINALITY_CATEGORY_THRESHOLD and unique_ratio >= HIGH_CARDINALITY_CATEGORY_RATIO


def _is_numeric_series(series) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def _is_boolean_series(series) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_bool_dtype(series))


def _is_integer_like_series(series) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_integer_dtype(series))


def _is_string_like_series(series) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series))
