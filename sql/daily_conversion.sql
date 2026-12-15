-- Conversion rate by variant and the day a user entered the experiment.
-- Used to spot novelty effects (lift that fades over time).
SELECT
    first_seen_date::DATE AS cohort_date,
    variant,
    COUNT(*)                         AS users,
    AVG(converted)                   AS conversion_rate,
    AVG(revenue_gbp)                 AS revenue_per_user
FROM user_metrics
GROUP BY 1, 2
ORDER BY 1, 2;
