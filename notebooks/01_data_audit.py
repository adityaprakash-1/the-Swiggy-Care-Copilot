
"""Run the Part A raw-data audit and exploratory analysis."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import audit_orders, read_orders, read_tickets


ORDERS_PATH = ROOT / "data" / "raw" / "orders.csv"
TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
DOCS_DIR = ROOT / "docs"


def markdown_table(data, index=True):
    """Convert a pandas DataFrame or Series into a Markdown table."""

    if isinstance(data, pd.Series):
        data = data.to_frame()

    headers = []

    if index:
        headers.append(data.index.name or "Column")

    headers.extend(str(column) for column in data.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row_index, row in data.iterrows():
        values = []

        if index:
            values.append(str(row_index))

        values.extend(str(value) for value in row.tolist())
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def main():
    """Load raw data, perform audits, and write reports."""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load raw datasets
    orders = read_orders(str(ORDERS_PATH))
    tickets = read_tickets(str(TICKETS_PATH))

    print("Raw data loaded successfully.")
    print("Orders shape:", orders.shape)
    print("Tickets shape:", tickets.shape)

    # 2. Audit orders
    audit = audit_orders(orders)

    audit_report = f"""# Raw Data Audit

## Orders dataset

- Rows and columns: {audit["shape"]}
- Duplicate rows: {audit["duplicate_rows"]}

### Column data types

{markdown_table(audit["dtypes"])}

### Missing values

{markdown_table(audit["missing"])}

### Numeric summary

{markdown_table(audit["describe"])}
"""

    # 3. Ticket category counts
    ticket_counts = tickets["category"].value_counts().sort_index()

    audit_report += f"""

## Support tickets dataset

- Rows and columns: {tickets.shape}

### Ticket category counts

{markdown_table(ticket_counts)}
"""

    (DOCS_DIR / "data_audit.md").write_text(
        audit_report,
        encoding="utf-8"
    )

    # 4. Five-number summaries
    numeric_columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]

    summary = orders[numeric_columns].describe().loc[
        ["min", "25%", "50%", "75%", "max"]
    ]

    # 5. Outlier analysis using IQR
    outlier_results = {}

    for column in numeric_columns:
        values = orders[column].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        outlier_count = int(
            ((values < lower_fence) | (values > upper_fence)).sum()
        )

        outlier_results[column] = {
            "lower_fence": lower_fence,
            "upper_fence": upper_fence,
            "outlier_count": outlier_count,
        }

    outlier_table = pd.DataFrame(outlier_results).T

    # 6. Skewness analysis
    skewness = orders[numeric_columns].skew().sort_values(
        key=lambda values: values.abs(),
        ascending=False
    )

    # 7. Correlation with refund_requested
    numeric_data = orders.select_dtypes(include="number")

    correlations = numeric_data.corr()["refund_requested"].sort_values(
        ascending=False
    )

    # 8. Refund rates by important categories
    refund_by_city = orders.groupby("city_tier")[
        "refund_requested"
    ].mean()

    refund_by_payment = orders.groupby("payment_mode")[
        "refund_requested"
    ].mean()

    refund_by_weather = orders.groupby("weather")[
        "refund_requested"
    ].mean()

    # 9. EDA interpretation
    interpretation = """
## Key findings and interpretation

1. Actual delivery time has the strongest positive correlation
   with refund requests among the numerical features.

2. Rainy weather has a higher observed refund rate than clear weather.

3. Tier-2 cities have a higher observed refund rate than Metro cities.

4. Order value is strongly right-skewed, indicating a small number
   of unusually high-value orders.

5. The raw dataset contains duplicate rows and missing values in
   restaurant_rating and customer_age.

6. Correlation and group-level refund rates show associations;
   they do not establish causation.

7. IQR-based outlier counts identify statistical extremes and do
   not necessarily represent data errors or the eight injected
   extreme outliers mentioned in the assignment.
"""

    # 10. Write EDA report
    eda_report = f"""# Exploratory Data Analysis

## Five-number summaries

{markdown_table(summary)}

## Outlier analysis

{markdown_table(outlier_table)}

## Skewness

{markdown_table(skewness)}

## Correlation with refund_requested

{markdown_table(correlations)}

## Refund rate by city tier

{markdown_table(refund_by_city)}

## Refund rate by payment mode

{markdown_table(refund_by_payment)}

## Refund rate by weather

{markdown_table(refund_by_weather)}

{interpretation}
"""

    (DOCS_DIR / "eda_findings.md").write_text(
        eda_report,
        encoding="utf-8"
    )

    # 11. Display results
    print("\nData audit completed.")
    print("Created: docs/data_audit.md")
    print("Created: docs/eda_findings.md")

    print("\nDuplicate rows:", audit["duplicate_rows"])

    print("\nMissing values:")
    print(audit["missing"])

    print("\nRefund rate:")
    print(orders["refund_requested"].mean())

    print("\nRefund rates by weather:")
    print(refund_by_weather)

    print("\nRefund rates by city tier:")
    print(refund_by_city)

    print("\nSkewness:")
    print(skewness)


if __name__ == "__main__":
    main()
