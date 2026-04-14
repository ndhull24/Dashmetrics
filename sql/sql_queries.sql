-- =============================================================================
-- DashMetrics — SQL Analytics & OKR Reporting
-- Module 2 | DoorDash Data Science Project
-- =============================================================================
-- Run against: dashmetrics.duckdb
-- Tool:        DuckDB CLI  OR  python okr_report.py
-- Sections:
--   A. Core business health
--   B. Market performance
--   C. Dasher analytics
--   D. Customer analytics
--   E. Support & CSAT
--   F. OKR dashboard queries
--   G. Window functions & advanced SQL
-- =============================================================================


-- =============================================================================
-- A. CORE BUSINESS HEALTH
-- =============================================================================

-- A1. Daily order volume + revenue with 7-day rolling average
--     (Classic north-star metric — every DS interview asks about this)
SELECT
    date_trunc('day', placed_at)::DATE                          AS order_date,
    count(*)                                                    AS total_orders,
    count(*) FILTER (WHERE status = 'delivered')                AS delivered_orders,
    count(*) FILTER (WHERE status = 'cancelled')                AS cancelled_orders,
    round(sum(total_usd) FILTER (WHERE status = 'delivered'), 2) AS gmv_usd,
    round(
        avg(count(*)) OVER (
            ORDER BY date_trunc('day', placed_at)
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 0
    )                                                           AS orders_7d_rolling_avg,
    round(
        count(*) FILTER (WHERE status = 'cancelled') * 100.0 / count(*), 2
    )                                                           AS cancellation_rate_pct
FROM fact_orders
GROUP BY 1
ORDER BY 1;


-- A2. Weekly GMV and order growth (week-over-week)
WITH weekly AS (
    SELECT
        date_trunc('week', placed_at)::DATE AS week_start,
        count(*)                             AS orders,
        round(sum(total_usd), 2)             AS gmv_usd
    FROM fact_orders
    WHERE status = 'delivered'
    GROUP BY 1
)
SELECT
    week_start,
    orders,
    gmv_usd,
    round((orders - lag(orders) OVER (ORDER BY week_start)) * 100.0
          / lag(orders) OVER (ORDER BY week_start), 1)   AS orders_wow_pct,
    round((gmv_usd - lag(gmv_usd) OVER (ORDER BY week_start)) * 100.0
          / lag(gmv_usd) OVER (ORDER BY week_start), 1)  AS gmv_wow_pct
FROM weekly
ORDER BY 1;


-- A3. Revenue breakdown by component
SELECT
    round(sum(subtotal_usd), 2)      AS total_subtotal,
    round(sum(delivery_fee_usd), 2)  AS total_delivery_fees,
    round(sum(service_fee_usd), 2)   AS total_service_fees,
    round(sum(tip_usd), 2)           AS total_tips,
    round(sum(total_usd), 2)         AS total_gmv,
    round(avg(total_usd), 2)         AS avg_order_value,
    round(avg(subtotal_usd), 2)      AS avg_subtotal,
    round(avg(tip_usd), 2)           AS avg_tip
FROM fact_orders
WHERE status = 'delivered';


-- A4. DashPass vs non-DashPass performance
SELECT
    is_dashpass,
    count(*)                                                     AS orders,
    round(count(*) * 100.0 / sum(count(*)) OVER (), 1)          AS pct_of_orders,
    round(avg(total_usd), 2)                                     AS avg_order_value,
    round(avg(subtotal_usd), 2)                                  AS avg_subtotal,
    round(avg(total_delivery_min), 1)                            AS avg_delivery_min,
    round(avg(customer_rating), 2)                               AS avg_rating,
    round(sum(count(*)) FILTER (WHERE status = 'cancelled')
          OVER (PARTITION BY is_dashpass) * 100.0 / count(*), 2) AS cancel_rate_pct
FROM fact_orders
GROUP BY 1
ORDER BY 1;


-- =============================================================================
-- B. MARKET PERFORMANCE
-- =============================================================================

-- B1. Market scorecard — the slide every weekly business review has
SELECT
    o.market,
    count(*)                                                            AS total_orders,
    count(*) FILTER (WHERE o.status = 'delivered')                     AS delivered,
    round(count(*) FILTER (WHERE o.status = 'delivered') * 100.0
          / count(*), 1)                                               AS delivery_rate_pct,
    round(sum(o.total_usd) FILTER (WHERE o.status = 'delivered'), 0)  AS gmv_usd,
    round(avg(o.total_usd), 2)                                         AS avg_order_value,
    round(avg(o.total_delivery_min), 1)                                AS avg_delivery_min,
    round(avg(o.customer_rating), 2)                                   AS avg_customer_rating,
    count(DISTINCT o.customer_id)                                      AS unique_customers,
    count(DISTINCT o.dasher_id)                                        AS active_dashers
FROM fact_orders o
GROUP BY 1
ORDER BY gmv_usd DESC;


-- B2. Market × restaurant tier heatmap (order volume)
SELECT
    market,
    count(*) FILTER (WHERE restaurant_tier = 'QSR')           AS qsr_orders,
    count(*) FILTER (WHERE restaurant_tier = 'fast_casual')   AS fast_casual_orders,
    count(*) FILTER (WHERE restaurant_tier = 'casual_dining') AS casual_dining_orders,
    count(*) FILTER (WHERE restaurant_tier = 'ghost_kitchen') AS ghost_kitchen_orders,
    count(*) FILTER (WHERE restaurant_tier = 'premium')       AS premium_orders
FROM fact_orders
GROUP BY 1
ORDER BY 1;


-- B3. Weather impact by market
SELECT
    market,
    weather_condition,
    count(*)                                                      AS orders,
    round(avg(total_delivery_min), 1)                            AS avg_delivery_min,
    round(avg(customer_rating), 2)                               AS avg_rating,
    round(count(*) FILTER (WHERE status = 'cancelled') * 100.0
          / count(*), 2)                                          AS cancel_rate_pct
FROM fact_orders
GROUP BY 1, 2
ORDER BY 1, avg_delivery_min;


-- =============================================================================
-- C. DASHER ANALYTICS
-- =============================================================================

-- C1. Dasher performance tier summary
SELECT
    d.performance_tier,
    count(DISTINCT d.dasher_id)               AS dashers,
    round(avg(d.acceptance_rate), 3)           AS avg_acceptance_rate,
    round(avg(d.completion_rate), 3)           AS avg_completion_rate,
    round(avg(d.avg_customer_rating), 2)       AS avg_customer_rating,
    count(o.order_id)                          AS total_deliveries,
    round(avg(o.total_delivery_min), 1)        AS avg_delivery_min,
    round(avg(o.tip_usd), 2)                   AS avg_tip_earned
FROM dim_dashers d
LEFT JOIN fact_orders o
       ON d.dasher_id = o.dasher_id
      AND o.status = 'delivered'
GROUP BY 1
ORDER BY avg_customer_rating DESC;


-- C2. Top 20 dashers by completed deliveries (leaderboard)
SELECT
    d.dasher_id,
    d.first_name || ' ' || d.last_name         AS dasher_name,
    d.market,
    d.performance_tier,
    d.vehicle_type,
    count(o.order_id)                           AS deliveries,
    round(avg(o.total_delivery_min), 1)         AS avg_delivery_min,
    round(avg(o.customer_rating), 2)            AS avg_rating,
    round(sum(o.tip_usd), 2)                    AS total_tips_earned
FROM dim_dashers d
JOIN fact_orders o ON d.dasher_id = o.dasher_id AND o.status = 'delivered'
GROUP BY 1, 2, 3, 4, 5
ORDER BY deliveries DESC
LIMIT 20;


-- C3. Dasher efficiency: deliveries per hour by vehicle type
SELECT
    d.vehicle_type,
    count(DISTINCT d.dasher_id)          AS dashers,
    round(avg(d.avg_deliveries_per_hr), 2) AS avg_deliveries_per_hr,
    round(avg(o.distance_mi), 2)           AS avg_distance_mi,
    round(avg(o.total_delivery_min), 1)    AS avg_delivery_min
FROM dim_dashers d
JOIN fact_orders o ON d.dasher_id = o.dasher_id AND o.status = 'delivered'
GROUP BY 1
ORDER BY avg_deliveries_per_hr DESC;


-- C4. Dasher churn risk — active dashers with declining weekly deliveries
WITH weekly_deliveries AS (
    SELECT
        dasher_id,
        date_trunc('week', placed_at)::DATE AS week_start,
        count(*)                             AS deliveries
    FROM fact_orders
    WHERE status = 'delivered'
    GROUP BY 1, 2
),
dasher_trend AS (
    SELECT
        dasher_id,
        corr(row_number() OVER (PARTITION BY dasher_id ORDER BY week_start),
             deliveries)                    AS delivery_trend   -- negative = declining
    FROM weekly_deliveries
    GROUP BY 1
    HAVING count(*) >= 4                                        -- at least 4 weeks of data
)
SELECT
    d.dasher_id,
    d.performance_tier,
    d.market,
    round(dt.delivery_trend, 3)            AS delivery_trend_corr,
    CASE WHEN dt.delivery_trend < -0.5 THEN 'high_churn_risk'
         WHEN dt.delivery_trend < 0    THEN 'moderate_risk'
         ELSE 'stable'
    END                                    AS churn_risk
FROM dasher_trend dt
JOIN dim_dashers d ON dt.dasher_id = d.dasher_id
ORDER BY delivery_trend_corr ASC
LIMIT 50;


-- =============================================================================
-- D. CUSTOMER ANALYTICS
-- =============================================================================

-- D1. Customer segment performance
SELECT
    c.segment,
    count(DISTINCT c.customer_id)                               AS customers,
    count(o.order_id)                                           AS total_orders,
    round(count(o.order_id) * 1.0 / count(DISTINCT c.customer_id), 1) AS orders_per_customer,
    round(avg(o.total_usd), 2)                                  AS avg_order_value,
    round(sum(o.total_usd), 0)                                  AS total_revenue,
    round(avg(o.customer_rating), 2)                            AS avg_rating_given
FROM dim_customers c
LEFT JOIN fact_orders o ON c.customer_id = o.customer_id AND o.status = 'delivered'
GROUP BY 1
ORDER BY total_revenue DESC;


-- D2. Cohort retention — what % of customers who ordered in week 1 came back?
WITH first_order AS (
    SELECT
        customer_id,
        min(date_trunc('week', placed_at))::DATE AS cohort_week
    FROM fact_orders
    WHERE status = 'delivered'
    GROUP BY 1
),
customer_weeks AS (
    SELECT
        f.customer_id,
        fo.cohort_week,
        date_trunc('week', o.placed_at)::DATE                   AS order_week,
        datediff('week', fo.cohort_week,
                 date_trunc('week', o.placed_at)::DATE)          AS weeks_since_first
    FROM fact_orders o
    JOIN first_order fo ON o.customer_id = fo.customer_id
    JOIN first_order f  ON o.customer_id = f.customer_id
    WHERE o.status = 'delivered'
)
SELECT
    cohort_week,
    weeks_since_first,
    count(DISTINCT customer_id)                                  AS active_customers,
    round(count(DISTINCT customer_id) * 100.0 /
          first_value(count(DISTINCT customer_id))
            OVER (PARTITION BY cohort_week ORDER BY weeks_since_first), 1) AS retention_pct
FROM customer_weeks
GROUP BY 1, 2
ORDER BY 1, 2;


-- D3. RFM segmentation — Recency, Frequency, Monetary
--     (Core analytical pattern for customer health)
WITH rfm_raw AS (
    SELECT
        customer_id,
        datediff('day', max(placed_at)::DATE, DATE '2024-12-31') AS recency_days,
        count(*)                                                   AS frequency,
        round(sum(total_usd), 2)                                  AS monetary
    FROM fact_orders
    WHERE status = 'delivered'
    GROUP BY 1
),
rfm_scored AS (
    SELECT *,
        ntile(5) OVER (ORDER BY recency_days ASC)  AS r_score,   -- lower recency = better
        ntile(5) OVER (ORDER BY frequency DESC)     AS f_score,
        ntile(5) OVER (ORDER BY monetary DESC)      AS m_score
    FROM rfm_raw
)
SELECT
    customer_id,
    recency_days,
    frequency,
    monetary,
    r_score, f_score, m_score,
    (r_score + f_score + m_score)                  AS rfm_total,
    CASE
        WHEN r_score >= 4 AND f_score >= 4         THEN 'champions'
        WHEN r_score >= 3 AND f_score >= 3         THEN 'loyal'
        WHEN r_score >= 4 AND f_score <= 2         THEN 'new_promising'
        WHEN r_score <= 2 AND f_score >= 3         THEN 'at_risk'
        WHEN r_score <= 2 AND f_score <= 2         THEN 'lost'
        ELSE 'potential_loyalist'
    END                                            AS rfm_segment
FROM rfm_scored
ORDER BY rfm_total DESC;


-- D4. Customer cuisine affinity (what drives repeat orders?)
SELECT
    restaurant_cuisine,
    count(*)                                          AS orders,
    count(DISTINCT customer_id)                       AS unique_customers,
    round(count(*) * 1.0 / count(DISTINCT customer_id), 2) AS orders_per_customer,
    round(avg(total_usd), 2)                          AS avg_order_value,
    round(avg(customer_rating), 2)                    AS avg_rating
FROM fact_orders
WHERE status = 'delivered'
GROUP BY 1
ORDER BY orders DESC;


-- =============================================================================
-- E. SUPPORT & CSAT
-- =============================================================================

-- E1. Support ticket volume and resolution by category
SELECT
    category,
    count(*)                                                        AS tickets,
    round(count(*) * 100.0 / sum(count(*)) OVER (), 1)             AS pct_of_total,
    round(avg(resolution_hrs), 2)                                   AS avg_resolution_hrs,
    round(avg(csat_score), 2)                                       AS avg_csat,
    round(count(*) FILTER (WHERE is_escalated) * 100.0
          / count(*), 1)                                            AS escalation_rate_pct,
    round(count(*) FILTER (WHERE recontact) * 100.0
          / count(*), 1)                                            AS recontact_rate_pct
FROM fact_support_tickets
GROUP BY 1
ORDER BY tickets DESC;


-- E2. CSAT trend over time (weekly)
SELECT
    date_trunc('week', created_at)::DATE    AS week_start,
    count(*)                                AS tickets,
    round(avg(csat_score), 3)               AS avg_csat,
    round(avg(resolution_hrs), 2)           AS avg_resolution_hrs,
    round(count(*) FILTER (WHERE recontact) * 100.0 / count(*), 1) AS recontact_pct
FROM fact_support_tickets
WHERE csat_score IS NOT NULL
GROUP BY 1
ORDER BY 1;


-- E3. Channel performance (in-app vs chat vs phone)
SELECT
    channel,
    count(*)                                AS tickets,
    round(avg(csat_score), 2)               AS avg_csat,
    round(avg(resolution_hrs), 2)           AS avg_resolution_hrs,
    round(count(*) FILTER (WHERE status = 'resolved') * 100.0
          / count(*), 1)                    AS resolution_rate_pct
FROM fact_support_tickets
GROUP BY 1
ORDER BY avg_csat DESC;


-- E4. A/B experiment preview — AI-assisted support impact
--     (Full statistical test done in Module 3 notebook)
SELECT
    experiment_group,
    count(*)                                                    AS tickets,
    round(avg(resolution_hrs), 3)                              AS avg_resolution_hrs,
    round(avg(csat_score), 3)                                  AS avg_csat,
    round(count(*) FILTER (WHERE recontact) * 100.0
          / count(*), 1)                                        AS recontact_pct,
    round(count(*) FILTER (WHERE is_escalated) * 100.0
          / count(*), 1)                                        AS escalation_pct
FROM fact_support_tickets
WHERE experiment_group IS NOT NULL
GROUP BY 1
ORDER BY 1;


-- =============================================================================
-- F. OKR DASHBOARD QUERIES
-- =============================================================================
-- These are the exact query shapes a DS would write for a weekly OKR review.
-- Each maps to a real DoorDash north-star or supporting metric.

-- F1. NORTH STAR: Weekly active customers (WAC)
SELECT
    date_trunc('week', placed_at)::DATE AS week_start,
    count(DISTINCT customer_id)          AS weekly_active_customers
FROM fact_orders
WHERE status = 'delivered'
GROUP BY 1
ORDER BY 1;


-- F2. OKR: On-time delivery rate
--     Target: >= 85% of orders delivered within 45 minutes
SELECT
    date_trunc('week', placed_at)::DATE                          AS week_start,
    count(*)                                                     AS delivered_orders,
    count(*) FILTER (WHERE total_delivery_min <= 45)             AS on_time_orders,
    round(count(*) FILTER (WHERE total_delivery_min <= 45) * 100.0
          / count(*), 1)                                         AS on_time_rate_pct
FROM fact_orders
WHERE status = 'delivered'
GROUP BY 1
ORDER BY 1;


-- F3. OKR: Customer satisfaction score (CSAT >= 4.0 target)
SELECT
    date_trunc('week', t.created_at)::DATE    AS week_start,
    round(avg(t.csat_score), 3)               AS avg_csat,
    count(*) FILTER (WHERE t.csat_score >= 4) AS satisfied_tickets,
    count(*)                                  AS total_rated_tickets,
    round(count(*) FILTER (WHERE t.csat_score >= 4) * 100.0
          / count(*), 1)                      AS csat_4plus_rate_pct
FROM fact_support_tickets t
WHERE csat_score IS NOT NULL
GROUP BY 1
ORDER BY 1;


-- F4. OKR: Support recontact rate (target < 10%)
SELECT
    date_trunc('week', created_at)::DATE                      AS week_start,
    count(*)                                                   AS tickets,
    count(*) FILTER (WHERE recontact)                          AS recontacts,
    round(count(*) FILTER (WHERE recontact) * 100.0
          / count(*), 1)                                       AS recontact_rate_pct
FROM fact_support_tickets
GROUP BY 1
ORDER BY 1;


-- F5. OKR: Dasher activation rate (% of active dashers completing >= 5 deliveries/week)
WITH dasher_weekly AS (
    SELECT
        dasher_id,
        date_trunc('week', placed_at)::DATE AS week_start,
        count(*)                             AS deliveries
    FROM fact_orders
    WHERE status = 'delivered'
    GROUP BY 1, 2
)
SELECT
    week_start,
    count(DISTINCT dasher_id)                                        AS active_dashers,
    count(DISTINCT dasher_id) FILTER (WHERE deliveries >= 5)         AS productive_dashers,
    round(count(DISTINCT dasher_id) FILTER (WHERE deliveries >= 5)
          * 100.0 / count(DISTINCT dasher_id), 1)                    AS productive_dasher_pct
FROM dasher_weekly
GROUP BY 1
ORDER BY 1;


-- F6. FULL OKR SNAPSHOT — single-query weekly summary card
--     This is what you'd build a Slack bot or dashboard on
WITH base_week AS (
    SELECT date_trunc('week', placed_at)::DATE AS week_start FROM fact_orders
    WHERE placed_at >= DATE '2024-12-01'
    GROUP BY 1
    ORDER BY 1 DESC LIMIT 1
),
orders_kpi AS (
    SELECT
        count(*)                                                        AS total_orders,
        count(*) FILTER (WHERE status = 'delivered')                   AS delivered,
        round(sum(total_usd) FILTER (WHERE status = 'delivered'), 0)   AS gmv,
        round(avg(total_delivery_min) FILTER (WHERE status='delivered'),1) AS avg_delivery_min,
        round(count(*) FILTER (WHERE total_delivery_min <= 45 AND status='delivered') * 100.0
              / count(*) FILTER (WHERE status='delivered'), 1)         AS on_time_pct,
        count(DISTINCT customer_id) FILTER (WHERE status='delivered')  AS wac
    FROM fact_orders
    WHERE date_trunc('week', placed_at)::DATE = (SELECT week_start FROM base_week)
),
support_kpi AS (
    SELECT
        round(avg(csat_score), 2)                                      AS avg_csat,
        round(count(*) FILTER (WHERE recontact) * 100.0 / count(*),1) AS recontact_pct,
        round(avg(resolution_hrs), 2)                                  AS avg_resolution_hrs
    FROM fact_support_tickets
    WHERE date_trunc('week', created_at)::DATE = (SELECT week_start FROM base_week)
      AND csat_score IS NOT NULL
)
SELECT
    (SELECT week_start FROM base_week)  AS week_of,
    o.total_orders,
    o.delivered,
    o.gmv                               AS gmv_usd,
    o.avg_delivery_min,
    o.on_time_pct                       AS on_time_delivery_pct,
    o.wac                               AS weekly_active_customers,
    s.avg_csat,
    s.recontact_pct,
    s.avg_resolution_hrs
FROM orders_kpi o, support_kpi s;


-- =============================================================================
-- G. WINDOW FUNCTIONS & ADVANCED SQL
-- =============================================================================
-- These demonstrate the "strong SQL" the JD asks for explicitly.

-- G1. Running total GMV with market rank per week
SELECT
    date_trunc('week', placed_at)::DATE                     AS week_start,
    market,
    round(sum(total_usd), 0)                                AS weekly_gmv,
    round(sum(sum(total_usd)) OVER (
        PARTITION BY market
        ORDER BY date_trunc('week', placed_at)
    ), 0)                                                   AS cumulative_gmv,
    rank() OVER (
        PARTITION BY date_trunc('week', placed_at)
        ORDER BY sum(total_usd) DESC
    )                                                       AS market_rank_this_week
FROM fact_orders
WHERE status = 'delivered'
GROUP BY 1, 2
ORDER BY 1, market_rank_this_week;


-- G2. Customer order gap analysis (days between consecutive orders)
WITH ordered AS (
    SELECT
        customer_id,
        placed_at,
        lag(placed_at) OVER (PARTITION BY customer_id ORDER BY placed_at) AS prev_order_at
    FROM fact_orders
    WHERE status = 'delivered'
)
SELECT
    customer_id,
    round(avg(datediff('day', prev_order_at, placed_at)), 1) AS avg_days_between_orders,
    min(datediff('day', prev_order_at, placed_at))           AS min_gap_days,
    max(datediff('day', prev_order_at, placed_at))           AS max_gap_days,
    count(*)                                                  AS orders
FROM ordered
WHERE prev_order_at IS NOT NULL
GROUP BY 1
HAVING count(*) >= 3
ORDER BY avg_days_between_orders ASC
LIMIT 100;


-- G3. Restaurant performance percentile ranking per market
SELECT
    r.restaurant_id,
    r.name,
    r.market,
    r.tier,
    count(o.order_id)                                       AS orders,
    round(avg(o.customer_rating), 2)                        AS avg_rating,
    round(sum(o.total_usd), 0)                              AS total_gmv,
    percent_rank() OVER (
        PARTITION BY r.market
        ORDER BY sum(o.total_usd)
    )                                                       AS gmv_percentile_in_market,
    percent_rank() OVER (
        PARTITION BY r.tier
        ORDER BY avg(o.customer_rating)
    )                                                       AS rating_percentile_in_tier
FROM dim_restaurants r
JOIN fact_orders o ON r.restaurant_id = o.restaurant_id AND o.status = 'delivered'
GROUP BY 1, 2, 3, 4
ORDER BY total_gmv DESC
LIMIT 100;


-- G4. Late delivery root-cause breakdown
--     (> 60 min = late; diagnose where time is lost)
SELECT
    CASE
        WHEN prep_time_min > 30                        THEN 'slow_restaurant'
        WHEN travel_time_min > 30                      THEN 'long_distance'
        WHEN weather_condition IN ('heavy_rain','snow') THEN 'bad_weather'
        WHEN total_delivery_min > 60
             AND prep_time_min <= 30
             AND travel_time_min <= 30                 THEN 'dasher_delay'
        ELSE 'on_time'
    END                                                AS delay_root_cause,
    count(*)                                           AS orders,
    round(avg(total_delivery_min), 1)                  AS avg_delivery_min,
    round(avg(customer_rating), 2)                     AS avg_rating
FROM fact_orders
WHERE status = 'delivered'
GROUP BY 1
ORDER BY orders DESC;
