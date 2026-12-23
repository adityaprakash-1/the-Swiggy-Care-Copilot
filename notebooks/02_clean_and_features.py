
"""Clean raw orders and generate engineered features."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (
    clean_orders,
    engineer_features,
    read_orders,
    save_processed_orders,
)


def main():
    raw_path = ROOT / "data" / "raw" / "orders.csv"
    processed_path = ROOT / "data" / "processed" / "orders_cleaned.csv"
    features_path = ROOT / "data" / "processed" / "orders_features.csv"
    report_path = ROOT / "docs" / "cleaning_report.md"

    # Load original raw data.
    orders = read_orders(str(raw_path))

    print("Original orders:", orders.shape)

    # Clean data.
    cleaned = clean_orders(orders)

    print("Cleaned orders:", cleaned.shape)
    print("Remaining duplicates:", cleaned.duplicated().sum())
    print("Remaining missing values:", cleaned.isna().sum().sum())

    # Engineer features.
    featured = engineer_features(cleaned)

    # Save processed datasets.
    save_processed_orders(cleaned, str(processed_path))
    save_processed_orders(featured, str(features_path))

    # Create cleaning report.
    report = f"""# Data Cleaning and Feature Engineering

## Dataset dimensions

- Raw orders: {orders.shape[0]}
- Cleaned orders: {cleaned.shape[0]}
- Engineered feature dataset: {featured.shape[0]}

## Cleaning operations

1. Removed exact duplicate rows.
2. Converted order_date into datetime format.
3. Filled missing restaurant_rating values with the median.
4. Filled missing customer_age values with the median.
5. Removed rows with invalid dates.
6. Reset the DataFrame index.

## Feature engineering

- delivery_delay_min
- is_late
- order_day_of_week
- order_month
- is_peak_hour
- customer_age_group
- order_value_group

## Validation

- Remaining duplicate rows: {cleaned.duplicated().sum()}
- Remaining missing cells: {cleaned.isna().sum().sum()}

## Output files

- data/processed/orders_cleaned.csv
- data/processed/orders_features.csv
"""

    report_path.write_text(report, encoding="utf-8")

    print("\nCleaning completed successfully.")
    print("Created:", processed_path)
    print("Created:", features_path)
    print("Created:", report_path)


if __name__ == "__main__":
    main()
