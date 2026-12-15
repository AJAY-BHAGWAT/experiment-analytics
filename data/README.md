# Data

The CSVs are generated, not committed. Run `make data` (or `python -m abtest.data`) to create:

| File | Grain | Columns |
|---|---|---|
| `users.csv` | one row per user | `user_id, variant, device, country, is_new_user, pre_period_spend, first_seen_date` |
| `orders.csv` | one row per order | `order_id, user_id, order_ts, amount_gbp` |

Generation is seeded (`SimConfig.seed = 42`), so results are fully reproducible.
