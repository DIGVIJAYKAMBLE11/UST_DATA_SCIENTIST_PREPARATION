-- ============================================================
-- 03_analysis_queries.sql
-- Purpose  : Exploratory and reporting queries for data analysis,
--            model monitoring, and business insight communication
-- ============================================================

-- ── 1. Target Leakage / Label Distribution Check ─────────────────────────

SELECT
    churned_90d,
    COUNT(*)                                       AS count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
FROM vw_model_training_population
GROUP BY churned_90d
ORDER BY churned_90d;


-- ── 2. Missing Value Audit ────────────────────────────────────────────────

-- Dynamically assess null rates for key modelling columns
SELECT
    'credit_score'        AS column_name, COUNT(*) FILTER (WHERE credit_score IS NULL)        AS null_count, COUNT(*) AS total FROM dim_customers
UNION ALL
SELECT 'age',             COUNT(*) FILTER (WHERE age IS NULL),             COUNT(*) FROM dim_customers
UNION ALL
SELECT 'annual_income_band', COUNT(*) FILTER (WHERE annual_income_band IS NULL), COUNT(*) FROM dim_customers
ORDER BY null_count DESC;


-- ── 3. Feature Distribution by Churn Label ───────────────────────────────

SELECT
    churned_90d,
    ROUND(AVG(txn_count_90d),     2)   AS avg_txn_count,
    ROUND(AVG(txn_total_90d),     2)   AS avg_spend,
    ROUND(AVG(days_since_last_txn), 2) AS avg_recency,
    ROUND(AVG(tenure_months),     2)   AS avg_tenure,
    ROUND(AVG(decline_rate),      4)   AS avg_decline_rate,
    ROUND(AVG(online_ratio),      4)   AS avg_online_ratio,
    COUNT(*)                           AS n
FROM (
    -- Replace with your actual feature extraction query
    SELECT * FROM vw_model_training_population
    LEFT JOIN (SELECT * FROM txn_stats) t USING (customer_id)
) combined
GROUP BY churned_90d;


-- ── 4. Model Performance Over Time (Production Monitoring) ───────────────

-- Requires a predictions table populated by the inference pipeline
SELECT
    DATE_TRUNC('week', p.scored_at)            AS week,
    COUNT(*)                                   AS predictions,
    AVG(p.predicted_proba)                     AS avg_score,
    PERCENTILE_CONT(0.5) WITHIN GROUP (
        ORDER BY p.predicted_proba
    )                                          AS median_score,
    -- Actual outcome (requires join back after outcome realised)
    AVG(a.actual_label)                        AS actual_churn_rate,
    ROUND(
        AVG(CASE WHEN p.predicted_label = a.actual_label THEN 1 ELSE 0 END) * 100, 2
    )                                          AS accuracy_pct
FROM fact_model_predictions p
LEFT JOIN fact_actuals a
    ON p.customer_id = a.customer_id
    AND a.label_date BETWEEN p.scored_at AND p.scored_at + INTERVAL '90 days'
WHERE
    p.model_version = 'v1.0.0'
    AND p.scored_at >= CURRENT_DATE - INTERVAL '180 days'
GROUP BY DATE_TRUNC('week', p.scored_at)
ORDER BY week;


-- ── 5. Population Stability Index (SQL version) ──────────────────────────

-- Compare score distributions between training and current production batch
WITH training_dist AS (
    SELECT
        WIDTH_BUCKET(predicted_proba, 0, 1, 10) AS bucket,
        COUNT(*) AS cnt
    FROM fact_model_predictions
    WHERE batch_type = 'TRAINING'
    GROUP BY bucket
),
prod_dist AS (
    SELECT
        WIDTH_BUCKET(predicted_proba, 0, 1, 10) AS bucket,
        COUNT(*) AS cnt
    FROM fact_model_predictions
    WHERE
        batch_type = 'PRODUCTION'
        AND scored_at >= CURRENT_DATE - INTERVAL '7 days'
    GROUP BY bucket
),
combined AS (
    SELECT
        COALESCE(t.bucket, p.bucket)           AS bucket,
        COALESCE(t.cnt, 0)                     AS train_cnt,
        COALESCE(p.cnt, 0)                     AS prod_cnt
    FROM training_dist t
    FULL OUTER JOIN prod_dist p USING (bucket)
),
totals AS (
    SELECT SUM(train_cnt) AS total_train, SUM(prod_cnt) AS total_prod
    FROM combined
)

SELECT
    bucket,
    ROUND(train_cnt::NUMERIC / total_train * 100, 2) AS train_pct,
    ROUND(prod_cnt::NUMERIC  / total_prod  * 100, 2) AS prod_pct,
    ROUND(
        (prod_cnt::NUMERIC / total_prod - train_cnt::NUMERIC / total_train)
        * LN(
            (prod_cnt::NUMERIC / total_prod + 1e-8)
            / (train_cnt::NUMERIC / total_train + 1e-8)
          ),
        6
    )                                                AS psi_contribution
FROM combined, totals
ORDER BY bucket;


-- ── 6. Top Predictive Segments (post-model analysis) ─────────────────────

SELECT
    region,
    annual_income_band,
    ROUND(AVG(predicted_proba), 4)      AS avg_churn_score,
    ROUND(AVG(actual_label),    4)      AS actual_churn_rate,
    COUNT(*)                            AS n,
    -- Lift over baseline
    ROUND(
        AVG(predicted_proba) / NULLIF(AVG(AVG(predicted_proba)) OVER (), 0),
        3
    )                                   AS lift
FROM fact_model_predictions p
JOIN dim_customers c USING (customer_id)
LEFT JOIN fact_actuals a USING (customer_id)
WHERE p.scored_at >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY region, annual_income_band
HAVING COUNT(*) >= 50
ORDER BY avg_churn_score DESC
LIMIT 20;
