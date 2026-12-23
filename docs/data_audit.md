# Raw Data Audit

## Orders dataset

- Rows and columns: (4080, 21)
- Duplicate rows: 80

### Column data types

| Column | 0 |
| --- | --- |
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

### Missing values

| Column | 0 |
| --- | --- |
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

### Numeric summary

| Column | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 3911.0 | 3885.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 |
| mean | 17.283333333333335 | 3.58921568627451 | 397.34387254901964 | 4.132034313725489 | 36.51225490196079 | 50.958333333333336 | 4.0840450012784455 | 40.7976833976834 | 557.5735294117648 | 10.91299019607843 | 370.72034313725493 | 0.10686274509803921 |
| std | 3.7803918132902994 | 1.5836196857807965 | 370.39971470136044 | 2.368741188095372 | 9.91717832360384 | 18.839660459874544 | 0.49188410880103767 | 13.888690387778997 | 293.4215389917623 | 5.775061812302756 | 184.1742515072196 | 0.30897653221480886 |
| min | 10.0 | 1.0 | 95.0 | 0.4 | 15.0 | 13.0 | 2.5 | 18.0 | 3.0 | 1.0 | 156.0 | 0.0 |
| 25% | 14.0 | 2.0 | 244.75 | 2.4 | 29.0 | 39.0 | 3.7 | 28.0 | 417.75 | 5.0 | 262.0 | 0.0 |
| 50% | 18.0 | 3.0 | 312.0 | 3.7 | 35.0 | 49.0 | 4.1 | 41.0 | 588.0 | 13.0 | 298.5 | 0.0 |
| 75% | 20.0 | 5.0 | 430.0 | 5.4 | 42.0 | 59.0 | 4.4 | 53.0 | 755.0 | 15.0 | 355.0 | 0.0 |
| max | 23.0 | 9.0 | 8874.0 | 14.0 | 80.0 | 290.0 | 5.0 | 65.0 | 1309.0 | 22.0 | 963.0 | 1.0 |


## Support tickets dataset

- Rows and columns: (900, 4)

### Ticket category counts

| category | count |
| --- | --- |
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |
