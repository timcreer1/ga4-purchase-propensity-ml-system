-- ============================================================================
-- 1. Select development-period events with valid session identifiers
-- ============================================================================
WITH base AS (
    SELECT
        user_pseudo_id,
        ga_session_id,
        event_timestamp,
        event_name
    FROM `ga4-project-490603.ga4_capstone.events_base`
    WHERE user_pseudo_id IS NOT NULL
        AND TRIM(user_pseudo_id) != ''
        AND ga_session_id IS NOT NULL
        AND event_timestamp >= UNIX_MICROS(TIMESTAMP('2020-11-01'))
        AND event_timestamp < UNIX_MICROS(TIMESTAMP('2020-12-27'))
),

-- ============================================================================
-- 2. Group events sharing the same timestamp
-- ============================================================================
timestamp_buckets AS (
    SELECT
        user_pseudo_id,
        ga_session_id,
        event_timestamp,

        COUNT(*) AS bucket_events,
        COUNTIF(event_name = 'purchase') > 0 AS has_purchase,
        COUNTIF(event_name = 'view_item') > 0 AS has_product_view,
        COUNTIF(event_name = 'session_start') > 0 AS has_session_start

    FROM base
    GROUP BY user_pseudo_id, ga_session_id, event_timestamp
),

-- ============================================================================
-- 3. Calculate cumulative observed event counts
-- ============================================================================
ordered_events AS (
    SELECT
        *,
        SUM(bucket_events) OVER (
            PARTITION BY user_pseudo_id, ga_session_id
            ORDER BY event_timestamp
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cumulative_events
    FROM timestamp_buckets
),

-- ============================================================================
-- 4. Identify prediction landmarks and first purchase timestamps
-- ============================================================================
session_landmarks AS (
    SELECT
        user_pseudo_id,
        ga_session_id,

        MIN(event_timestamp) AS session_start_ts,
        SUM(bucket_events) AS total_events,

        MIN(IF(cumulative_events >= 3, event_timestamp, NULL)) AS event_3_ts,
        MIN(IF(cumulative_events >= 5, event_timestamp, NULL)) AS event_5_ts,
        MIN(IF(cumulative_events >= 10, event_timestamp, NULL)) AS event_10_ts,

        MIN(IF(has_product_view, event_timestamp, NULL)) AS first_view_ts,
        MIN(IF(has_purchase, event_timestamp, NULL)) AS first_purchase_ts,

        LOGICAL_OR(has_session_start) AS has_session_start

    FROM ordered_events
    GROUP BY user_pseudo_id, ga_session_id
),

-- ============================================================================
-- 5. Convert candidate landmarks into long format
-- ============================================================================
candidate_scores AS (
    SELECT
        s.user_pseudo_id,
        s.ga_session_id,
        s.session_start_ts,
        s.first_purchase_ts,
        s.has_session_start,
        candidate.landmark,
        candidate.score_ts

    FROM session_landmarks s
    CROSS JOIN UNNEST([
        STRUCT('event_3' AS landmark, event_3_ts AS score_ts),
        STRUCT('event_5', event_5_ts),
        STRUCT('event_10', event_10_ts),
        STRUCT('first_product_view', first_view_ts)
    ]) AS candidate

    -- Exclude sessions first observed on the extraction boundary day
    WHERE s.session_start_ts >= UNIX_MICROS(TIMESTAMP('2020-11-02'))
),

-- ============================================================================
-- 6. Establish eligibility at each prediction landmark
-- ============================================================================
eligibility AS (
    SELECT
        *,

        CASE
            WHEN score_ts IS NULL
                THEN 'landmark_not_reached'

            WHEN score_ts + 1800000000 >
                UNIX_MICROS(TIMESTAMP('2020-12-27'))
                THEN 'incomplete_horizon'

            WHEN first_purchase_ts <= score_ts
                THEN 'already_purchased'

            ELSE 'eligible'
        END AS eligibility_status

    FROM candidate_scores
),

-- ============================================================================
-- 7. Construct future outcome labels
-- ============================================================================
labelled AS (
    SELECT
        *,

        CASE
            WHEN eligibility_status != 'eligible' THEN NULL

            WHEN first_purchase_ts > score_ts
                AND first_purchase_ts <= score_ts + 1800000000
                THEN 1

            ELSE 0
        END AS y_purchase_30m,

        SAFE_DIVIDE(
            first_purchase_ts - score_ts, 60000000.0
        ) AS minutes_to_purchase,

        SAFE_DIVIDE(
            score_ts - session_start_ts, 1000000.0
        ) AS seconds_to_score

    FROM eligibility
)

-- ============================================================================
-- 8. Summarise candidate prediction landmarks
-- ============================================================================
SELECT
    l.landmark,

    COUNT(*) AS total_sessions,
    COUNTIF(l.first_purchase_ts IS NOT NULL) AS total_purchase_sessions,

    COUNTIF(l.eligibility_status = 'landmark_not_reached')
        AS landmark_not_reached,

    COUNTIF(l.eligibility_status = 'already_purchased')
        AS already_purchased,

    COUNTIF(l.eligibility_status = 'incomplete_horizon')
        AS incomplete_horizon,

    COUNTIF(l.eligibility_status = 'eligible')
        AS eligible_sessions,

    COUNTIF(l.eligibility_status = 'eligible' AND b.bucket_events > 1)
        AS eligible_tied_timestamp,

    COUNTIF(l.eligibility_status = 'eligible' AND NOT l.has_session_start)
        AS eligible_without_session_start,

    ROUND(100 * SAFE_DIVIDE(
        COUNTIF(l.eligibility_status = 'eligible'), COUNT(*)
    ), 4) AS eligible_coverage_pct,

    COUNTIF(l.y_purchase_30m = 1) AS future_purchases,

    ROUND(100 * SAFE_DIVIDE(
        COUNTIF(l.y_purchase_30m = 1),
        COUNTIF(l.eligibility_status = 'eligible')
    ), 4) AS future_purchase_rate_pct,

    ROUND(100 * SAFE_DIVIDE(
        COUNTIF(l.y_purchase_30m = 1),
        COUNTIF(l.first_purchase_ts IS NOT NULL)
    ), 4) AS purchase_opportunity_coverage_pct,

    ROUND(APPROX_QUANTILES(
        IF(l.eligibility_status = 'eligible', l.seconds_to_score, NULL), 100
    )[SAFE_OFFSET(50)], 2) AS median_seconds_to_score,

    ROUND(APPROX_QUANTILES(
        IF(l.y_purchase_30m = 1, l.minutes_to_purchase, NULL), 100
    )[SAFE_OFFSET(50)], 2) AS median_minutes_to_purchase,

    ROUND(APPROX_QUANTILES(
        IF(l.y_purchase_30m = 1, l.minutes_to_purchase, NULL), 100
    )[SAFE_OFFSET(25)], 2) AS p25_minutes_to_purchase

FROM labelled l
LEFT JOIN timestamp_buckets b
    ON l.user_pseudo_id = b.user_pseudo_id
    AND l.ga_session_id = b.ga_session_id
    AND l.score_ts = b.event_timestamp

GROUP BY l.landmark
ORDER BY CASE l.landmark
    WHEN 'event_3' THEN 1
    WHEN 'event_5' THEN 2
    WHEN 'event_10' THEN 3
    WHEN 'first_product_view' THEN 4
END;