
"""Refund-risk prediction utilities for Swiggy Care Copilot."""

from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "tuned_logistic_regression.joblib"
)

THRESHOLD = 0.5

MODEL_FEATURES = [
    "order_hour",
    "city",
    "city_tier",
    "cuisine_category",
    "membership_level",
    "payment_mode",
    "weather",
    "items_count",
    "order_value_inr",
    "delivery_distance_km",
    "promised_eta_min",
    "restaurant_rating",
    "customer_age",
    "customer_tenure_days",
    "orders_last_90d",
    "avg_order_value_inr",
    "order_day_of_week",
    "order_month",
    "is_peak_hour",
    "customer_age_group",
    "order_value_group",
]


def load_model():
    """Load the saved champion refund-risk model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Champion model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_one(order_dict):
    """Predict refund risk for one order."""
    if not isinstance(order_dict, dict):
        raise TypeError("order_dict must be a dictionary.")

    missing = [
        column
        for column in MODEL_FEATURES
        if column not in order_dict
    ]

    if missing:
        raise ValueError(
            f"Missing required model features: {missing}"
        )

    model = load_model()
    features = pd.DataFrame(
        [{column: order_dict[column] for column in MODEL_FEATURES}]
    )

    probability = float(model.predict_proba(features)[0][1])

    return {
        "risk_probability": probability,
        "threshold": THRESHOLD,
        "high_risk": bool(probability >= THRESHOLD),
    }


def predict_batch(input_csv, output_csv):
    """Predict refund risk for every order in a CSV file."""
    input_path = Path(input_csv)
    output_path = Path(output_csv)

    data = pd.read_csv(input_path)

    missing = [
        column
        for column in MODEL_FEATURES
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {missing}"
        )

    model = load_model()
    probabilities = model.predict_proba(
        data[MODEL_FEATURES]
    )[:, 1]

    result = data.copy()
    result["risk_probability"] = probabilities
    result["risk_threshold"] = THRESHOLD
    result["high_risk"] = probabilities >= THRESHOLD

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    result.to_csv(output_path, index=False)

    return result
