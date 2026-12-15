-- One row per user with experiment metrics.
-- Run by DuckDB directly over the CSV files (see src/abtest/warehouse.py).
WITH order_agg AS (
    SELECT
        user_id,
        COUNT(*)                AS n_orders,
        SUM(amount_gbp)         AS revenue_gbp,
        MIN(order_ts)           AS first_order_ts
    FROM orders
    GROUP BY user_id
)
SELECT
    u.user_id,
    u.variant,
    u.device,
    u.country,
    u.is_new_user,
    u.first_seen_date,
    u.pre_period_spend,
    COALESCE(o.n_orders, 0)            AS n_orders,
    COALESCE(o.revenue_gbp, 0)         AS revenue_gbp,
    (o.n_orders IS NOT NULL)::INTEGER  AS converted,
    DATE_DIFF('hour', u.first_seen_date, o.first_order_ts) AS hours_to_first_order
FROM users u
LEFT JOIN order_agg o USING (user_id)
ORDER BY u.user_id;
