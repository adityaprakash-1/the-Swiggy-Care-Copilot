
"""Customer segmentation using order behaviour."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def prepare_customer_data(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order data into customer-level features."""

    customer_data = orders.groupby("customer_id").agg(
        total_orders=("order_id", "count"),
        avg_order_value=("order_value_inr", "mean"),
        total_spend=("order_value_inr", "sum"),
        avg_delivery_distance=("delivery_distance_km", "mean"),
        avg_delivery_delay=("delivery_delay_min", "mean"),
        refund_rate=("refund_requested", "mean"),
        customer_tenure_days=("customer_tenure_days", "max"),
    ).reset_index()

    return customer_data


def run_segmentation(
    customer_data: pd.DataFrame,
    n_clusters: int = 4
) -> pd.DataFrame:
    """Scale customer features and assign KMeans clusters."""

    feature_columns = [
        "total_orders",
        "avg_order_value",
        "total_spend",
        "avg_delivery_distance",
        "avg_delivery_delay",
        "refund_rate",
        "customer_tenure_days",
    ]

    model_data = customer_data[feature_columns].copy()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(model_data)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    result = customer_data.copy()
    result["segment"] = model.fit_predict(scaled_data)

    return result


def save_segments(
    segments: pd.DataFrame,
    output_path: str
) -> None:
    """Save customer segmentation results."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    segments.to_csv(output, index=False)
