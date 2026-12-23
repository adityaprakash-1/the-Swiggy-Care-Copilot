
"""Data loading, auditing, cleaning, and feature engineering utilities."""

from pathlib import Path

import pandas as pd


def read_orders(path: str) -> pd.DataFrame:
    """Read the raw orders CSV file."""
    return pd.read_csv(path)


def read_tickets(path: str) -> pd.DataFrame:
    """Read the raw support tickets CSV file."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return key data-quality checks for an orders DataFrame."""
    numeric_columns = df.select_dtypes(include="number")

    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": numeric_columns.describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean order records without modifying the original DataFrame.

    Removes duplicate rows, handles missing values, and converts
    the order date to datetime.
    """
    cleaned = df.copy()

    # Remove exact duplicate rows.
    cleaned = cleaned.drop_duplicates().copy()

    # Convert dates using day-first format (DD-MM-YYYY).
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        dayfirst=True,
        errors="coerce"
    )

    # Fill missing numerical values using medians.
    for column in ["restaurant_rating", "customer_age"]:
        cleaned[column] = cleaned[column].fillna(
            cleaned[column].median()
        )

    # Remove rows with invalid dates.
    cleaned = cleaned.dropna(subset=["order_date"]).copy()

    # Reset row numbering.
    cleaned = cleaned.reset_index(drop=True)

    return cleaned


def save_processed_orders(
    df: pd.DataFrame,
    output_path: str
) -> None:
    """Save cleaned orders to the processed data directory."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features for downstream modelling."""
    featured = df.copy()

    # Delivery delay in minutes.
    featured["delivery_delay_min"] = (
        featured["actual_delivery_min"]
        - featured["promised_eta_min"]
    )

    # Whether delivery was late.
    featured["is_late"] = (
        featured["delivery_delay_min"] > 0
    ).astype(int)

    # Order date features.
    featured["order_day_of_week"] = (
        featured["order_date"].dt.dayofweek
    )

    featured["order_month"] = (
        featured["order_date"].dt.month
    )

    # Peak ordering hours.
    featured["is_peak_hour"] = (
        featured["order_hour"].between(18, 22)
    ).astype(int)

    # Customer age groups.
    featured["customer_age_group"] = pd.cut(
        featured["customer_age"],
        bins=[0, 25, 35, 50, 100],
        labels=["18-25", "26-35", "36-50", "50+"],
        include_lowest=True
    ).astype(str)

    # Order value groups.
    featured["order_value_group"] = pd.cut(
        featured["order_value_inr"],
        bins=[0, 250, 500, 1000, float("inf")],
        labels=["Low", "Medium", "High", "Very High"],
        include_lowest=True
    ).astype(str)

    return featured
