
"""Data loading and raw order audit utilities."""

import pandas as pd


def read_orders(path: str) -> pd.DataFrame:
    """Read the raw orders CSV file."""
    return pd.read_csv(path)


def read_tickets(path: str) -> pd.DataFrame:
    """Read the raw support tickets CSV file."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return the key data-quality checks for an orders DataFrame."""
    numeric_columns = df.select_dtypes(include="number")

    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": numeric_columns.describe(),
    }
