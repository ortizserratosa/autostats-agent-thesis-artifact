#!/usr/bin/env python
"""Generate the frontend regression demo dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "processed" / "frontend_demo_regression.csv"


def main() -> int:
    rng = np.random.default_rng(2031)
    rows = 180
    price_index = rng.normal(100.0, 12.0, rows)
    ad_spend = rng.gamma(shape=3.0, scale=8.0, size=rows)
    promotion_depth = rng.uniform(0.0, 0.35, rows)
    competitor_price = price_index * 0.88 + rng.normal(7.0, 3.5, rows)
    web_visits = 450 + 12.0 * ad_spend + rng.normal(0.0, 55.0, rows)
    region = rng.choice(["north", "south", "east", "west"], p=[0.28, 0.26, 0.22, 0.24], size=rows)
    channel = rng.choice(["retail", "online", "partner"], p=[0.42, 0.38, 0.20], size=rows)
    seasonality = np.sin(np.arange(rows) / 12.0) * 4.5
    region_effect = np.select(
        [region == "north", region == "south", region == "east", region == "west"],
        [4.0, -2.5, 1.5, 0.0],
    )
    channel_effect = np.select([channel == "online", channel == "partner"], [3.5, -1.0], default=0.0)
    noise_scale = 2.5 + 7.0 * promotion_depth
    revenue_growth = (
        18.0
        + 0.19 * price_index
        + 0.11 * competitor_price
        + 0.05 * web_visits
        + 7.5 * promotion_depth
        + region_effect
        + channel_effect
        + seasonality
        + rng.normal(0.0, noise_scale)
    )
    frame = pd.DataFrame(
        {
            "account_id": [f"acct-{index:04d}" for index in range(rows)],
            "week_start": pd.date_range("2025-01-06", periods=rows, freq="W-MON").astype(str),
            "price_index": price_index.round(3),
            "competitor_price": competitor_price.round(3),
            "ad_spend_k": ad_spend.round(3),
            "promotion_depth": promotion_depth.round(3),
            "web_visits": web_visits.round(2),
            "region": region,
            "channel": channel,
            "target": revenue_growth.round(3),
        }
    )
    frame.loc[frame.index % 37 == 0, "promotion_depth"] = np.nan
    frame.loc[frame.index % 41 == 0, "channel"] = np.nan
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
