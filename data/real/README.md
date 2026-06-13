# Real Public Regression Datasets

These datasets are prepared for thesis case studies of AutoStats-Agent. They are intentionally small enough to keep runs reproducible and avoid heavy data management. Target columns are named explicitly below.

## california_housing

- File: `data/real/california_housing.csv`
- Source: scikit-learn fetch_california_housing, originally obtained from StatLib and derived from the 1990 U.S. census.
- Source URL: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
- License / usage note: Public benchmark distributed through scikit-learn. The upstream dataset description does not state a separate dataset license; use here is limited to academic benchmarking with source attribution.
- Target column: `med_house_value_100k`
- Rows: `20640`
- Columns: `9`
- Feature types: {"categorical": [], "numeric": ["median_income", "median_house_age", "average_rooms", "average_bedrooms", "population", "average_occupancy", "latitude", "longitude"]}
- Minimal preprocessing: Renamed columns to stable snake_case names. No rows or predictors were removed.
- Why useful for AutoStats-Agent: A clean real-world tabular regression benchmark with numeric census-block features and a continuous housing-value target.
- Known preprocessing issues:
  - The target is capped in the original dataset, so high-value districts are censored.
  - Latitude and longitude encode spatial structure but are treated as ordinary numeric predictors by the MVP executor.
- Expected modeling challenges:
  - Nonlinear spatial effects may favor tree/gradient boosting models over simple linear baselines.
  - The target cap can limit interpretability of residual diagnostics near the upper bound.

## bike_sharing_day

- File: `data/real/bike_sharing_day.csv`
- Source: UCI Machine Learning Repository Bike Sharing dataset, daily file.
- Source URL: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- License / usage note: Creative Commons Attribution 4.0 International (CC BY 4.0), as stated by UCI.
- Target column: `total_rentals`
- Rows: `731`
- Columns: `13`
- Feature types: {"categorical": ["season", "year", "month", "holiday", "weekday", "workingday", "weather_situation"], "numeric": ["temperature_normalized", "feeling_temperature_normalized", "humidity_normalized", "windspeed"], "time_like": ["date"]}
- Minimal preprocessing: Used day.csv, renamed columns to stable snake_case names, converted coded calendar/weather fields to categorical strings, and removed instant/casual/registered because instant is an index and casual plus registered sum to the target.
- Why useful for AutoStats-Agent: A compact real-world demand regression case with weather and calendar predictors, no missing values, and clear licensing.
- Known preprocessing issues:
  - The date column is intentionally left for schema inspection and excluded by the workflow as time-like.
  - Calendar variables are categorical codes; richer forecasting treatment is out of scope for this regression-only MVP.
- Expected modeling challenges:
  - Demand has seasonal and weather-driven nonlinearities.
  - The executor uses random splits rather than temporal validation, so results should not be described as forecasting performance.

## Reproducibility

Regenerate these files with:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_real_datasets.py
```
