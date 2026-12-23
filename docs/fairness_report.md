# Group Fairness Evaluation

Performance comparisons across customer groups.

| group_column       | group      |   customers_or_orders |   actual_refund_rate |   precision |   recall |
|:-------------------|:-----------|----------------------:|---------------------:|------------:|---------:|
| city               | Pune       |                    60 |               0.1167 |      0.1556 |   1      |
| city               | Hyderabad  |                   117 |               0.1197 |      0.1489 |   0.5    |
| city               | Bengaluru  |                   157 |               0.1019 |      0.2105 |   0.75   |
| city               | Lucknow    |                    35 |               0.0571 |      0.1    |   1      |
| city               | Coimbatore |                    30 |               0.1667 |      0.1429 |   0.2    |
| city               | Chennai    |                    62 |               0.0323 |      0.0385 |   0.5    |
| city               | Mumbai     |                   120 |               0.1333 |      0.1212 |   0.25   |
| city               | Delhi      |                   118 |               0.1017 |      0.2308 |   0.5    |
| city               | Jaipur     |                    67 |               0.0896 |      0.1143 |   0.6667 |
| city               | Indore     |                    34 |               0.1471 |      0.2    |   1      |
| city_tier          | Metro      |                   634 |               0.1057 |      0.1581 |   0.5522 |
| city_tier          | Tier-2     |                   166 |               0.1084 |      0.1379 |   0.6667 |
| membership_level   | Gold       |                   446 |               0.0964 |      0.1635 |   0.6047 |
| membership_level   | Silver     |                   221 |               0.1222 |      0.1649 |   0.5926 |
| membership_level   | Basic      |                   133 |               0.1128 |      0.1077 |   0.4667 |
| customer_age_group | 36-50      |                   284 |               0.1197 |      0.1532 |   0.5588 |
| customer_age_group | 26-35      |                   140 |               0.1357 |      0.2222 |   0.6316 |
| customer_age_group | 18-25      |                   133 |               0.0977 |      0.122  |   0.3846 |
| customer_age_group | 50+        |                   243 |               0.0782 |      0.1275 |   0.6842 |