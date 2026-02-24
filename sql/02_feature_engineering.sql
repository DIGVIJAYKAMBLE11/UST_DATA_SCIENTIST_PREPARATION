-- ============================================================
-- 02_feature_engineering.sql
-- Purpose  : SQL-side feature computation before Python ingestion
--            (offloads heavy aggregations to the DB layer)
-- ============================================================

-- ── Rolling / Window Features ─────────────────────────────────────────────

-- Monthly spending trend per customer (last 6 months)
CREATE OR REPLACE VIEW vw_monthly_spending_trend AS
SELECT
    customer_id,
    DATE_TRUNC('month', txn_date)                      AS month,
    SUM(amount)                                         AS monthly_spend,
    COUNT(*)                                            AS monthly_txn_count,

    -- Month-over-month growth rate
    LAG(SUM(amount)) OVER (
        PARTITION BY customer_id ORDER BY DATE_TRUNC('month', txn_date)
    )                                                   AS prev_month_spend,

    ROUND(
        (SUM(amount) - LAG(SUM(amount)) OVER (
            PARTITION BY customer_id ORDER BY DATE_TRUNC('month', txn_date)
        )) / NULLIF(LAG(SUM(amount)) OVER (
            PARTITION BY customer_id ORDER BY DATE_TRUNC('month', txn_date)
        ), 0) * 100,
        2
    )                                                   AS mom_growth_pct,

    -- 3-month rolling average
    AVG(SUM(amount)) OVER (
        PARTITION BY customer_id
        ORDER BY DATE_TRUNC('month', txn_date)
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    )                                                   AS roll3m_avg_spend

FROM fact_transactions
WHERE
    txn_date >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '6 months'
    AND txn_status = 'COMPLETED'
GROUP BY customer_id, DATE_TRUNC('month', txn_date);


-- ── RFM (Recency / Frequency / Monetary) Scores ──────────────────────────

WITH rfm_raw AS (
    SELECT
        customer_id,
        EXTRACT(DAY FROM CURRENT_DATE - MAX(txn_date))  AS recency_days,
        COUNT(*)                                         AS frequency,
        SUM(amount)                                      AS monetary
    FROM fact_transactions
    WHERE
        txn_date >= CURRENT_DATE - INTERVAL '365 days'
        AND txn_status = 'COMPLETED'
    GROUP BY customer_id
),

rfm_ranked AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency_days DESC)  AS r_score,   -- lower days = higher score
        NTILE(5) OVER (ORDER BY frequency ASC)      AS f_score,
        NTILE(5) OVER (ORDER BY monetary ASC)       AS m_score
    FROM rfm_raw
)

SELECT
    customer_id,
    recency_days,
    frequency,
    ROUND(monetary, 2)    AS monetary,
    r_score,
    f_score,
    m_score,
    r_score + f_score + m_score                AS rfm_total_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4     THEN 'Champions'
        WHEN r_score >= 3 AND f_score >= 3     THEN 'Loyal Customers'
        WHEN r_score >= 4 AND f_score <= 2     THEN 'Recent Customers'
        WHEN r_score <= 2 AND f_score >= 3     THEN 'At Risk'
        WHEN r_score <= 2 AND f_score <= 2     THEN 'Hibernating'
        ELSE                                        'Potential Loyalists'
    END                                        AS rfm_segment
FROM rfm_ranked;


-- ── Product Affinity Matrix ───────────────────────────────────────────────

SELECT
    t.customer_id,
    -- Category flags (one-hot style at SQL level)
    MAX(CASE WHEN t.merchant_category = 'GROCERIES'    THEN 1 ELSE 0 END) AS has_grocery,
    MAX(CASE WHEN t.merchant_category = 'TRAVEL'       THEN 1 ELSE 0 END) AS has_travel,
    MAX(CASE WHEN t.merchant_category = 'DINING'       THEN 1 ELSE 0 END) AS has_dining,
    MAX(CASE WHEN t.merchant_category = 'ELECTRONICS'  THEN 1 ELSE 0 END) AS has_electronics,
    MAX(CASE WHEN t.merchant_category = 'HEALTHCARE'   THEN 1 ELSE 0 END) AS has_healthcare,
    MAX(CASE WHEN t.merchant_category = 'ENTERTAINMENT'THEN 1 ELSE 0 END) AS has_entertainment,
    -- Category spend share
    ROUND(
        SUM(CASE WHEN t.merchant_category = 'GROCERIES' THEN t.amount ELSE 0 END)
        / NULLIF(SUM(t.amount), 0) * 100, 2
    )                                                   AS grocery_spend_pct,
    ROUND(
        SUM(CASE WHEN t.merchant_category = 'TRAVEL' THEN t.amount ELSE 0 END)
        / NULLIF(SUM(t.amount), 0) * 100, 2
    )                                                   AS travel_spend_pct
FROM fact_transactions t
WHERE
    t.txn_date >= CURRENT_DATE - INTERVAL '90 days'
    AND t.txn_status = 'COMPLETED'
GROUP BY t.customer_id;
