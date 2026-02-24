-- ============================================================
-- 01_data_extraction.sql
-- Purpose  : Extract raw training data from operational tables
-- Author   : Senior Data Scientist
-- Database : PostgreSQL (compatible with most ANSI SQL dialects)
-- ============================================================

-- ── Customer & Transaction Tables (hypothetical schema) ──────────────────

-- Base customer snapshot for model training window
CREATE OR REPLACE VIEW vw_model_training_population AS
SELECT
    c.customer_id,
    c.age,
    c.gender,
    c.region,
    c.customer_since_date,
    c.annual_income_band,
    c.credit_score,
    c.is_active,
    -- Label: churned within 90 days of observation date
    CASE
        WHEN c.churn_date BETWEEN c.observation_date
                               AND c.observation_date + INTERVAL '90 days'
        THEN 1
        ELSE 0
    END AS churned_90d
FROM dim_customers c
WHERE
    c.observation_date BETWEEN '2023-01-01' AND '2023-12-31'
    AND c.data_quality_flag = 'CLEAN'
    AND c.is_test_account = FALSE;


-- ── Aggregate transactional features ─────────────────────────────────────

WITH txn_stats AS (
    SELECT
        t.customer_id,
        COUNT(*)                                             AS txn_count_90d,
        SUM(t.amount)                                        AS txn_total_90d,
        AVG(t.amount)                                        AS txn_avg_90d,
        MAX(t.amount)                                        AS txn_max_90d,
        MIN(t.amount)                                        AS txn_min_90d,
        STDDEV(t.amount)                                     AS txn_std_90d,
        COUNT(DISTINCT t.merchant_category)                  AS unique_categories_90d,
        COUNT(DISTINCT DATE_TRUNC('week', t.txn_date))       AS active_weeks_90d,
        SUM(CASE WHEN t.channel = 'ONLINE' THEN 1 ELSE 0 END) AS online_txn_count,
        SUM(CASE WHEN t.is_declined = TRUE  THEN 1 ELSE 0 END) AS declined_count,
        MAX(t.txn_date)                                      AS last_txn_date,
        MIN(t.txn_date)                                      AS first_txn_date
    FROM fact_transactions t
    WHERE
        t.txn_date >= CURRENT_DATE - INTERVAL '90 days'
        AND t.txn_status = 'COMPLETED'
    GROUP BY t.customer_id
)

SELECT
    p.customer_id,
    p.age,
    p.gender,
    p.region,
    p.annual_income_band,
    p.credit_score,
    p.churned_90d,

    -- Transactional features (LEFT JOIN to handle customers with no transactions)
    COALESCE(s.txn_count_90d,        0)    AS txn_count_90d,
    COALESCE(s.txn_total_90d,        0)    AS txn_total_90d,
    COALESCE(s.txn_avg_90d,          0)    AS txn_avg_90d,
    COALESCE(s.txn_max_90d,          0)    AS txn_max_90d,
    COALESCE(s.unique_categories_90d,0)    AS unique_categories_90d,
    COALESCE(s.active_weeks_90d,     0)    AS active_weeks_90d,
    COALESCE(s.online_txn_count,     0)    AS online_txn_count,
    COALESCE(s.declined_count,       0)    AS declined_count,

    -- Derived: days since last transaction (recency)
    CASE
        WHEN s.last_txn_date IS NULL THEN 999
        ELSE EXTRACT(DAY FROM CURRENT_DATE - s.last_txn_date)
    END AS days_since_last_txn,

    -- Derived: customer tenure in months
    EXTRACT(MONTH FROM AGE(CURRENT_DATE, p.customer_since_date)) AS tenure_months,

    -- Derived: online engagement ratio
    CASE
        WHEN COALESCE(s.txn_count_90d, 0) = 0 THEN 0
        ELSE ROUND(s.online_txn_count::NUMERIC / s.txn_count_90d, 4)
    END AS online_ratio,

    -- Derived: decline rate
    CASE
        WHEN COALESCE(s.txn_count_90d, 0) = 0 THEN 0
        ELSE ROUND(s.declined_count::NUMERIC / s.txn_count_90d, 4)
    END AS decline_rate

FROM vw_model_training_population p
LEFT JOIN txn_stats s ON p.customer_id = s.customer_id
ORDER BY p.customer_id;
