# Exploratory Data Analysis

## Five-number summaries

| Column | order_value_inr | delivery_distance_km | actual_delivery_min | restaurant_rating |
| --- | --- | --- | --- | --- |
| min | 95.0 | 0.4 | 13.0 | 2.5 |
| 25% | 244.75 | 2.4 | 39.0 | 3.7 |
| 50% | 312.0 | 3.7 | 49.0 | 4.1 |
| 75% | 430.0 | 5.4 | 59.0 | 4.4 |
| max | 8874.0 | 14.0 | 290.0 | 5.0 |

## Outlier analysis

| Column | lower_fence | upper_fence | outlier_count |
| --- | --- | --- | --- |
| order_value_inr | -33.125 | 707.875 | 421.0 |
| delivery_distance_km | -2.100000000000001 | 9.900000000000002 | 106.0 |
| actual_delivery_min | 9.0 | 89.0 | 108.0 |
| restaurant_rating | 2.65 | 5.450000000000001 | 13.0 |

## Skewness

| Column | 0 |
| --- | --- |
| order_value_inr | 12.342010346663503 |
| actual_delivery_min | 2.6293852948160534 |
| delivery_distance_km | 1.0593467431659607 |
| restaurant_rating | -0.13854473855081034 |

## Correlation with refund_requested

| Column | refund_requested |
| --- | --- |
| refund_requested | 1.0 |
| actual_delivery_min | 0.33432429821523024 |
| order_hour | 0.07691631405318894 |
| items_count | 0.05115687308266451 |
| avg_order_value_inr | 0.03337071227701949 |
| delivery_distance_km | 0.0197071794986595 |
| promised_eta_min | 0.017014221415233344 |
| order_value_inr | 0.00040501992036445057 |
| customer_age | -0.006183093447254515 |
| customer_tenure_days | -0.01538940694829432 |
| orders_last_90d | -0.03367000605960955 |
| restaurant_rating | -0.12036450929282944 |

## Refund rate by city tier

| city_tier | refund_requested |
| --- | --- |
| Metro | 0.10055521283158544 |
| Tier-2 | 0.13126491646778043 |

## Refund rate by payment mode

| payment_mode | refund_requested |
| --- | --- |
| Card | 0.10949868073878628 |
| Cash on Delivery | 0.1206896551724138 |
| UPI | 0.10009057971014493 |
| Wallet | 0.11483253588516747 |

## Refund rate by weather

| weather | refund_requested |
| --- | --- |
| Clear | 0.09790845710821461 |
| Rain | 0.1446862996158771 |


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

