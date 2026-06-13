#!/usr/bin/env python
"""Prepare lawful public real regression datasets for thesis case studies."""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


REAL_DIR = ROOT / "data" / "real"
BIKE_SHARING_ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(REAL_DIR))
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = [
        prepare_california_housing(output_dir),
        prepare_bike_sharing_day(output_dir),
    ]
    metadata_path = output_dir / "datasets_metadata.json"
    readme_path = output_dir / "README.md"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    readme_path.write_text(render_readme(metadata), encoding="utf-8")
    for item in metadata:
        print(f"{item['dataset_id']}: {item['path']} rows={item['rows']} columns={item['columns']} target={item['target']}")
    print(metadata_path)
    print(readme_path)
    return 0


def prepare_california_housing(output_dir: Path) -> dict:
    from sklearn.datasets import fetch_california_housing

    dataset = fetch_california_housing(as_frame=True, data_home=str(output_dir / ".sklearn_cache"))
    frame = dataset.frame.copy()
    rename_map = {
        "MedInc": "median_income",
        "HouseAge": "median_house_age",
        "AveRooms": "average_rooms",
        "AveBedrms": "average_bedrooms",
        "Population": "population",
        "AveOccup": "average_occupancy",
        "Latitude": "latitude",
        "Longitude": "longitude",
        "MedHouseVal": "med_house_value_100k",
    }
    frame = frame.rename(columns=rename_map)
    path = output_dir / "california_housing.csv"
    frame.to_csv(path, index=False)
    return {
        "dataset_id": "california_housing",
        "path": _project_relative(path),
        "source": "scikit-learn fetch_california_housing, originally obtained from StatLib and derived from the 1990 U.S. census.",
        "source_url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html",
        "license_or_usage_note": "Public benchmark distributed through scikit-learn. The upstream dataset description does not state a separate dataset license; use here is limited to academic benchmarking with source attribution.",
        "target": "med_house_value_100k",
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "feature_types": {
            "numeric": [column for column in frame.columns if column != "med_house_value_100k"],
            "categorical": [],
        },
        "preprocessing": "Renamed columns to stable snake_case names. No rows or predictors were removed.",
        "usefulness": "A clean real-world tabular regression benchmark with numeric census-block features and a continuous housing-value target.",
        "known_preprocessing_issues": [
            "The target is capped in the original dataset, so high-value districts are censored.",
            "Latitude and longitude encode spatial structure but are treated as ordinary numeric predictors by the MVP executor.",
        ],
        "expected_modeling_challenges": [
            "Nonlinear spatial effects may favor tree/gradient boosting models over simple linear baselines.",
            "The target cap can limit interpretability of residual diagnostics near the upper bound.",
        ],
    }


def prepare_bike_sharing_day(output_dir: Path) -> dict:
    archive_bytes = urlopen(BIKE_SHARING_ZIP_URL, timeout=30).read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        with archive.open("day.csv") as handle:
            import pandas as pd

            frame = pd.read_csv(handle)

    frame = frame.rename(
        columns={
            "dteday": "date",
            "yr": "year",
            "mnth": "month",
            "weathersit": "weather_situation",
            "temp": "temperature_normalized",
            "atemp": "feeling_temperature_normalized",
            "hum": "humidity_normalized",
            "cnt": "total_rentals",
        }
    )
    leakage_columns = ["instant", "casual", "registered"]
    frame = frame.drop(columns=[column for column in leakage_columns if column in frame.columns])
    categorical_columns = ["season", "year", "month", "holiday", "weekday", "workingday", "weather_situation"]
    for column in categorical_columns:
        if column in frame.columns:
            frame[column] = frame[column].astype("string")
    path = output_dir / "bike_sharing_day.csv"
    frame.to_csv(path, index=False)
    return {
        "dataset_id": "bike_sharing_day",
        "path": _project_relative(path),
        "source": "UCI Machine Learning Repository Bike Sharing dataset, daily file.",
        "source_url": "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
        "license_or_usage_note": "Creative Commons Attribution 4.0 International (CC BY 4.0), as stated by UCI.",
        "target": "total_rentals",
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "feature_types": {
            "numeric": [
                "temperature_normalized",
                "feeling_temperature_normalized",
                "humidity_normalized",
                "windspeed",
            ],
            "categorical": [column for column in categorical_columns if column in frame.columns],
            "time_like": ["date"],
        },
        "preprocessing": "Used day.csv, renamed columns to stable snake_case names, converted coded calendar/weather fields to categorical strings, and removed instant/casual/registered because instant is an index and casual plus registered sum to the target.",
        "usefulness": "A compact real-world demand regression case with weather and calendar predictors, no missing values, and clear licensing.",
        "known_preprocessing_issues": [
            "The date column is intentionally left for schema inspection and excluded by the workflow as time-like.",
            "Calendar variables are categorical codes; richer forecasting treatment is out of scope for this regression-only MVP.",
        ],
        "expected_modeling_challenges": [
            "Demand has seasonal and weather-driven nonlinearities.",
            "The executor uses random splits rather than temporal validation, so results should not be described as forecasting performance.",
        ],
    }


def render_readme(metadata: list[dict]) -> str:
    lines = [
        "# Real Public Regression Datasets",
        "",
        "These datasets are prepared for thesis case studies of AutoStats-Agent. They are intentionally small enough to keep runs reproducible and avoid heavy data management. Target columns are named explicitly below.",
        "",
    ]
    for item in metadata:
        lines.extend(
            [
                f"## {item['dataset_id']}",
                "",
                f"- File: `{item['path']}`",
                f"- Source: {item['source']}",
                f"- Source URL: {item['source_url']}",
                f"- License / usage note: {item['license_or_usage_note']}",
                f"- Target column: `{item['target']}`",
                f"- Rows: `{item['rows']}`",
                f"- Columns: `{item['columns']}`",
                f"- Feature types: {json.dumps(item['feature_types'], sort_keys=True)}",
                f"- Minimal preprocessing: {item['preprocessing']}",
                f"- Why useful for AutoStats-Agent: {item['usefulness']}",
                "- Known preprocessing issues:",
                *[f"  - {value}" for value in item["known_preprocessing_issues"]],
                "- Expected modeling challenges:",
                *[f"  - {value}" for value in item["expected_modeling_challenges"]],
                "",
            ]
        )
    lines.extend(
        [
            "## Reproducibility",
            "",
            "Regenerate these files with:",
            "",
            "```bash",
            "PYTHONPATH=src .venv/bin/python scripts/prepare_real_datasets.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
