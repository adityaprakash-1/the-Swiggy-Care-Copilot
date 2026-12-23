# Data Cleaning and Feature Engineering

## Dataset dimensions

- Raw orders: 4080
- Cleaned orders: 4000
- Engineered feature dataset: 4000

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

- Remaining duplicate rows: 0
- Remaining missing cells: 0

## Output files

- data/processed/orders_cleaned.csv
- data/processed/orders_features.csv
