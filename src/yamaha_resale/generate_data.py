"""Create a deterministic, clearly synthetic motorcycle resale dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from yamaha_resale.paths import DATA_PATH

MODEL_SPECS = {
    "FZ-S FI": {"segment": "street", "cc": 149, "mileage": 48, "anchor": 145_000, "weight": 0.18},
    "FZ-X": {"segment": "street", "cc": 149, "mileage": 45, "anchor": 165_000, "weight": 0.08},
    "R15 V4": {"segment": "sport", "cc": 155, "mileage": 42, "anchor": 190_000, "weight": 0.15},
    "MT-15": {"segment": "street", "cc": 155, "mileage": 45, "anchor": 180_000, "weight": 0.12},
    "Aerox 155": {"segment": "scooter", "cc": 155, "mileage": 40, "anchor": 170_000, "weight": 0.07},
    "RayZR 125": {"segment": "scooter", "cc": 125, "mileage": 52, "anchor": 105_000, "weight": 0.10},
    "Fascino 125": {"segment": "scooter", "cc": 125, "mileage": 50, "anchor": 100_000, "weight": 0.07},
    "FZ25": {"segment": "street", "cc": 249, "mileage": 38, "anchor": 155_000, "weight": 0.06},
    "R3": {"segment": "sport", "cc": 321, "mileage": 28, "anchor": 470_000, "weight": 0.035},
    "MT-03": {"segment": "street", "cc": 321, "mileage": 26, "anchor": 460_000, "weight": 0.025},
    "YZF-R1": {"segment": "superbike", "cc": 998, "mileage": 14, "anchor": 2_100_000, "weight": 0.005},
    "SZ-RR": {"segment": "commuter", "cc": 149, "mileage": 50, "anchor": 92_000, "weight": 0.105},
}

STATE_FACTORS = {
    "Tamil Nadu": 1.035,
    "Karnataka": 1.045,
    "Maharashtra": 1.055,
    "Kerala": 1.045,
    "Telangana": 1.025,
    "Delhi": 1.06,
    "Rajasthan": 0.97,
    "Uttar Pradesh": 0.965,
    "Gujarat": 1.00,
    "West Bengal": 0.985,
}


def make_dataset(rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Return generated records; every row is simulated, not a real listing."""
    if rows < 100:
        raise ValueError("Use at least 100 rows so the holdout split remains useful.")

    rng = np.random.default_rng(seed)
    names = np.array(list(MODEL_SPECS))
    weights = np.array([MODEL_SPECS[name]["weight"] for name in names], dtype=float)
    weights /= weights.sum()

    listing_start = np.datetime64("2024-01-01")
    listing_end = np.datetime64("2026-12-13")
    days = int((listing_end - listing_start).astype("timedelta64[D]").astype(int))
    listing_dates = listing_start + rng.integers(0, days, rows).astype("timedelta64[D]")
    dates = pd.to_datetime(listing_dates)
    years = dates.year.to_numpy()
    months = dates.month.to_numpy()

    model = rng.choice(names, size=rows, p=weights)
    segment = np.array([MODEL_SPECS[item]["segment"] for item in model])
    engine_cc = np.array([MODEL_SPECS[item]["cc"] for item in model], dtype=int)
    claimed_mileage = np.array([MODEL_SPECS[item]["mileage"] for item in model], dtype=float)
    anchor_price = np.array([MODEL_SPECS[item]["anchor"] for item in model], dtype=float)
    model_year = rng.integers(2014, 2027, size=rows)
    model_year = np.minimum(model_year, years)
    bike_age = np.maximum(0.15, years - model_year + (months - 1) / 12.0)

    states = np.array(list(STATE_FACTORS))
    state = rng.choice(states, size=rows)
    city_tier = rng.choice(["Tier 1", "Tier 2", "Tier 3"], rows, p=[0.30, 0.45, 0.25])
    tier_factor = np.select(
        [city_tier == "Tier 1", city_tier == "Tier 2"], [1.035, 1.0], default=0.975
    )
    state_factor = np.array([STATE_FACTORS[item] for item in state])
    listing_month = dates.strftime("%b").to_numpy()

    owner_count = rng.choice([1, 2, 3, 4], rows, p=[0.58, 0.27, 0.11, 0.04])
    annual_distance = rng.normal(9_000, 2_400, rows).clip(3_000, 16_000)
    odometer = (bike_age * annual_distance + rng.normal(0, 2_200, rows)).clip(500, 180_000)
    condition = (4.65 - 0.12 * bike_age - 0.16 * (owner_count - 1)
                 - 0.000008 * odometer + rng.normal(0, 0.42, rows)).clip(1.2, 5.0)
    service_history = rng.choice(["documented", "partial", "unknown"], rows, p=[0.48, 0.34, 0.18])
    insurance_status = np.where(
        rng.random(rows) < np.clip(0.82 - 0.045 * bike_age, 0.25, 0.82), "active", "expired"
    )
    seller_type = rng.choice(["individual", "dealer"], rows, p=[0.72, 0.28])

    original_price = anchor_price * np.exp(-0.012 * bike_age) * rng.normal(1.0, 0.035, rows)
    age_retention = np.exp(-0.125 * bike_age)
    quality_multiplier = (
        0.80 + 0.055 * condition + 0.045 * (service_history == "documented")
        + 0.018 * (insurance_status == "active") - 0.025 * (owner_count - 1)
    )
    mileage_multiplier = np.exp(-odometer / np.maximum(1.0, original_price) * 0.55)
    segment_multiplier = np.select(
        [segment == "sport", segment == "superbike", segment == "scooter"],
        [1.035, 0.94, 0.985], default=1.0,
    )
    noise = rng.lognormal(mean=0.0, sigma=0.075, size=rows)
    resale_price = original_price * age_retention * quality_multiplier * mileage_multiplier
    resale_price *= state_factor * tier_factor * segment_multiplier * noise
    resale_price = np.maximum(18_000, resale_price).round(-2).astype(int)

    # Ask prices and sell-through times add a second market-planning view.
    asking_premium = rng.normal(0.055, 0.045, rows).clip(-0.04, 0.24)
    listed_price = (resale_price * (1.0 + asking_premium)).round(-2).astype(int)
    seasonal_days = np.select([np.isin(months, [10, 11, 12]), np.isin(months, [6, 7, 8])], [0, 5], default=2)
    days_to_sell = (
        13 + np.maximum(0.0, asking_premium) * 135 + (5.0 - condition) * 7
        + 0.00008 * odometer + 5 * (seller_type == "individual")
        + 4 * (service_history == "unknown") + seasonal_days + rng.normal(0, 7, rows)
    ).clip(3, 150).round().astype(int)

    frame = pd.DataFrame({
        "listing_id": [f"SIM-{seed}-{i:05d}" for i in range(1, rows + 1)],
        "listing_date": dates.strftime("%Y-%m-%d"),
        "state": state,
        "city_tier": city_tier,
        "model": model,
        "segment": segment,
        "engine_cc": engine_cc,
        "model_year": model_year,
        "bike_age_years": bike_age.round(2),
        "odometer_km": odometer.round().astype(int),
        "owner_count": owner_count,
        "claimed_mileage_kmpl": claimed_mileage,
        "condition_score": condition.round(1),
        "insurance_status": insurance_status,
        "service_history": service_history,
        "seller_type": seller_type,
        "original_price_inr": original_price.round(-2).astype(int),
        "listed_price_inr": listed_price,
        "resale_price_inr": resale_price,
        "days_to_sell": days_to_sell,
    })
    return frame.sort_values("listing_date", kind="stable").reset_index(drop=True)


def save_dataset(path: Path = DATA_PATH, rows: int = 10_000, seed: int = 42) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = make_dataset(rows=rows, seed=seed)
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    path = save_dataset(args.output, args.rows, args.seed)
    print(f"Generated {args.rows:,} simulated rows: {path}")


if __name__ == "__main__":
    main()
