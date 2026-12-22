"""Train and evaluate a time-aware synthetic resale price model."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from yamaha_resale.paths import DATA_PATH, MODEL_PATH, REPORTS_DIR

TARGET = "resale_price_inr"
NUMERIC_FEATURES = [
    "engine_cc", "model_year", "bike_age_years", "odometer_km", "owner_count",
    "claimed_mileage_kmpl", "condition_score", "original_price_inr",
]
CATEGORICAL_FEATURES = [
    "model", "segment", "state", "city_tier", "insurance_status",
    "service_history", "seller_type", "listing_month",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline() -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    regressor = ExtraTreesRegressor(
        n_estimators=120,
        max_depth=16,
        max_leaf_nodes=128,
        min_samples_leaf=3,
        max_features=0.9,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", prep), ("regressor", regressor)])


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual).sum()
    return float(np.abs(actual - predicted).sum() / denominator) if denominator else float("nan")


def train_and_evaluate(data_path=DATA_PATH, model_path=MODEL_PATH, reports_dir=REPORTS_DIR) -> dict:
    frame = pd.read_csv(data_path, parse_dates=["listing_date"])
    frame["listing_month"] = frame["listing_date"].dt.strftime("%b")
    frame = frame.sort_values("listing_date", kind="stable")
    split_date = frame["listing_date"].quantile(0.80)
    train = frame[frame["listing_date"] <= split_date]
    test = frame[frame["listing_date"] > split_date]

    pipeline = build_pipeline()
    pipeline.fit(train[FEATURES], train[TARGET])
    prediction = pipeline.predict(test[FEATURES])
    actual = test[TARGET].to_numpy(dtype=float)
    metrics = {
        "rows_total": int(len(frame)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_through": train["listing_date"].max().strftime("%Y-%m-%d"),
        "test_from": test["listing_date"].min().strftime("%Y-%m-%d"),
        "mae_inr": round(float(mean_absolute_error(actual, prediction)), 2),
        "rmse_inr": round(float(np.sqrt(mean_squared_error(actual, prediction))), 2),
        "r2": round(float(r2_score(actual, prediction)), 4),
        "wape": round(wape(actual, prediction), 4),
        "data_notice": "Synthetic demonstration data; metrics do not measure real-market performance.",
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions = test[["listing_id", "listing_date", "model", "state", TARGET]].copy()
    predictions["predicted_resale_price_inr"] = np.maximum(0, prediction).round(0).astype(int)
    predictions["absolute_error_inr"] = (actual - prediction).__abs__().round(0).astype(int)
    predictions.to_csv(reports_dir / "predictions.csv", index=False)

    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importance = pipeline.named_steps["regressor"].feature_importances_
    importance_frame = pd.DataFrame({"feature": names, "importance": importance})
    importance_frame = importance_frame.sort_values("importance", ascending=False)
    importance_frame.to_csv(reports_dir / "feature_importance.csv", index=False)
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), indent=2))
