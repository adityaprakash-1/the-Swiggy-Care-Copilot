
"""Run customer segmentation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.segments import (
    prepare_customer_data,
    run_segmentation,
    save_segments,
)


def main():
    input_path = ROOT / "data" / "processed" / "orders_features.csv"
    output_path = ROOT / "data" / "processed" / "customer_segments.csv"
    report_path = ROOT / "docs" / "segmentation_report.md"

    orders = pd.read_csv(input_path)
    customer_data = prepare_customer_data(orders)

    segments = run_segmentation(customer_data)

    save_segments(segments, str(output_path))

    summary = segments.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_order_value=("avg_order_value", "mean"),
        avg_total_spend=("total_spend", "mean"),
        avg_refund_rate=("refund_rate", "mean"),
    ).round(2)

    report = f"""# Customer Segmentation Report

## Dataset

- Orders analysed: {len(orders)}
- Customers analysed: {len(customer_data)}
- Number of clusters: {segments['segment'].nunique()}

## Segment summary

{summary.to_string()}

## Output

- data/processed/customer_segments.csv
"""

    report_path.write_text(report, encoding="utf-8")

    print("Customer records:", len(customer_data))
    print("Segments created:", segments["segment"].nunique())
    print("\nSegment summary:")
    print(summary)
    print("\nCreated:", output_path)
    print("Created:", report_path)


if __name__ == "__main__":
    main()
