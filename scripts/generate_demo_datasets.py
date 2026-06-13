#!/usr/bin/env python
"""Generate reproducible realistic demo datasets for end-to-end audits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "demo"


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _clean_energy_dataset().to_csv(OUTPUT_DIR / "clean_energy_regression.csv", index=False)
    _nonlinear_claims_dataset().to_csv(OUTPUT_DIR / "nonlinear_claims_regression.csv", index=False)
    _messy_education_dataset().to_csv(OUTPUT_DIR / "messy_education_regression.csv", index=False)
    print(OUTPUT_DIR)
    return 0


def _clean_energy_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(1207)
    rows = 180
    floor_area = rng.normal(112.0, 24.0, rows).clip(52, 190)
    occupants = rng.integers(1, 6, rows)
    outdoor_temp_c = rng.normal(11.5, 5.5, rows)
    insulation_score = rng.uniform(0.35, 0.95, rows)
    appliance_index = rng.normal(100.0, 14.0, rows)
    heating_type = rng.choice(["gas", "electric", "heat_pump"], p=[0.48, 0.23, 0.29], size=rows)
    heating_effect = np.select([heating_type == "electric", heating_type == "heat_pump"], [34.0, -28.0], default=0.0)
    monthly_energy_kwh = (
        76.0
        + 2.85 * floor_area
        + 18.5 * occupants
        - 9.0 * outdoor_temp_c
        - 118.0 * insulation_score
        + 1.35 * appliance_index
        + heating_effect
        + rng.normal(0.0, 22.0, rows)
    )
    return pd.DataFrame(
        {
            "floor_area_m2": floor_area.round(2),
            "occupants": occupants,
            "outdoor_temp_c": outdoor_temp_c.round(2),
            "insulation_score": insulation_score.round(3),
            "appliance_index": appliance_index.round(2),
            "heating_type": heating_type,
            "monthly_energy_kwh": monthly_energy_kwh.round(2),
        }
    )


def _nonlinear_claims_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(7120)
    rows = 320
    driver_age = rng.integers(18, 78, rows)
    vehicle_age = rng.integers(0, 18, rows)
    annual_mileage_km = rng.gamma(shape=5.0, scale=2700.0, size=rows).clip(2500, 43000)
    prior_claims = rng.poisson(0.55, rows).clip(0, 5)
    telematics_score = rng.beta(5.0, 2.2, rows)
    region = rng.choice(["urban", "suburban", "rural", "coastal"], p=[0.38, 0.31, 0.21, 0.10], size=rows)
    vehicle_type = rng.choice(["compact", "sedan", "suv", "van"], p=[0.30, 0.36, 0.25, 0.09], size=rows)
    region_effect = np.select([region == "urban", region == "coastal", region == "rural"], [380.0, 210.0, -120.0], default=0.0)
    vehicle_effect = np.select([vehicle_type == "suv", vehicle_type == "van"], [260.0, 340.0], default=0.0)
    age_risk = 1050.0 * np.exp(-((driver_age - 22.0) / 6.5) ** 2) + 520.0 * np.exp(-((driver_age - 74.0) / 7.0) ** 2)
    mileage_centered = annual_mileage_km - 16000.0
    mileage_risk = 0.0000045 * mileage_centered**2 + 0.00000000022 * mileage_centered.clip(min=0) ** 3
    interaction = 1350.0 * prior_claims * (1.0 - telematics_score) ** 1.7
    high_risk_corner = 620.0 * ((driver_age < 26) & (vehicle_age > 8) & (telematics_score < 0.55))
    annual_claim_cost = (
        420.0
        + age_risk
        + 21.0 * vehicle_age
        + mileage_risk
        + interaction
        + high_risk_corner
        + region_effect
        + vehicle_effect
        + rng.normal(0.0, 110.0 + 45.0 * prior_claims, rows)
    ).clip(60.0)
    return pd.DataFrame(
        {
            "policy_id": [f"pol-{index:05d}" for index in range(rows)],
            "driver_age": driver_age,
            "vehicle_age": vehicle_age,
            "annual_mileage_km": annual_mileage_km.round(0).astype(int),
            "prior_claims": prior_claims,
            "telematics_score": telematics_score.round(3),
            "region": region,
            "vehicle_type": vehicle_type,
            "annual_claim_cost": annual_claim_cost.round(2),
        }
    )


def _messy_education_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(2036)
    rows = 240
    school_names = [f"school_{index:02d}" for index in range(1, 46)]
    school = rng.choice(school_names, size=rows)
    district = rng.choice([f"district_{index}" for index in range(1, 9)], size=rows)
    program_track = rng.choice(["general", "stem", "arts", "vocational"], p=[0.52, 0.24, 0.14, 0.10], size=rows)
    prior_gpa = rng.normal(7.0, 1.15, rows).clip(3.0, 10.0)
    attendance_rate = rng.beta(9.0, 2.2, rows).clip(0.42, 1.0)
    study_hours_week = rng.gamma(shape=3.0, scale=2.2, size=rows).clip(0.5, 22.0)
    tutoring_hours = rng.gamma(shape=1.6, scale=1.4, size=rows).clip(0.0, 9.0)
    parent_education_years = rng.normal(13.0, 2.7, rows).clip(6.0, 20.0)
    prior_absences = rng.poisson(5.5, rows).astype(float)
    track_effect = np.select([program_track == "stem", program_track == "arts", program_track == "vocational"], [4.2, 1.5, -2.2], default=0.0)
    district_effect_lookup = {f"district_{index}": float((index % 7) - 3) for index in range(1, 9)}
    district_effect = np.array([district_effect_lookup[value] for value in district], dtype=float)
    school_effect_lookup = {name: rng.normal(0.0, 2.5) for name in school_names}
    school_effect = np.array([school_effect_lookup[name] for name in school])
    final_exam_score = (
        23.0
        + 5.8 * prior_gpa
        + 18.0 * attendance_rate
        + 0.85 * study_hours_week
        + 0.75 * tutoring_hours
        + 0.55 * parent_education_years
        - 0.65 * prior_absences
        + track_effect
        + district_effect
        + school_effect
        + rng.normal(0.0, 5.5, rows)
    ).clip(0.0, 100.0)
    frame = pd.DataFrame(
        {
            "student_id": [f"stu-{index:05d}" for index in range(rows)],
            "enrollment_date": pd.date_range("2024-09-02", periods=rows, freq="D").astype(str),
            "school_name": school,
            "district": district,
            "program_track": program_track,
            "prior_gpa": prior_gpa.round(2),
            "attendance_rate": attendance_rate.round(3),
            "study_hours_week": study_hours_week.round(2),
            "tutoring_hours": tutoring_hours.round(2),
            "parent_education_years": parent_education_years.round(1),
            "prior_absences": prior_absences,
            "final_exam_score": final_exam_score.round(2),
        }
    )
    frame.loc[frame.index % 11 == 0, "tutoring_hours"] = np.nan
    frame.loc[frame.index % 13 == 0, "program_track"] = np.nan
    frame.loc[frame.index % 17 == 0, "parent_education_years"] = np.nan
    frame.loc[frame.index % 2 == 0, "prior_absences"] = np.nan
    return frame


if __name__ == "__main__":
    raise SystemExit(main())
