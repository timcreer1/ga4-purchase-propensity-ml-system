
-- ============================================================================
-- 1. Create the point-in-time prediction cohort
-- ============================================================================
CREATE TABLE `ga4-project-490603.ga4_propensity_ml.session_cohort` AS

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
        AND event_timestamp < UNIX_MICROS(TIMESTAMP('2021-02-01'))
),

source_boundary AS (
    SELECT MAX(event_timestamp) AS last_observed_ts
    FROM base
),

-- ============================================================================
-- 2. Group simultaneous events into timestamp buckets
-- ============================================================================
timestamp_buckets AS (
    SELECT
        user_pseudo_id,
        ga_session_id,
        event_timestamp,
        COUNT(*) AS bucket_events,
        COUNTIF(event_name = 'purchase') > 0 AS has_purchase,
        COUNTIF(event_name = 'session_start') > 0 AS has_session_start
    FROM base
    GROUP BY user_pseudo_id, ga_session_id, event_timestamp
),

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
-- 3. Identify the fifth-event prediction timestamp
-- ============================================================================
session_landmarks AS (
    SELECT
        user_pseudo_id,
        ga_session_id,

        MIN(event_timestamp) AS first_observed_ts,

        MIN(IF(cumulative_events >= 5, event_timestamp, NULL))
            AS score_ts,

        MIN(IF(has_purchase, event_timestamp, NULL))
            AS first_purchase_ts,

        MIN(IF(has_session_start, event_timestamp, NULL))
            AS first_session_start_ts

    FROM ordered_events
    GROUP BY user_pseudo_id, ga_session_id
),

-- ============================================================================
-- 4. Define chronological data partitions
-- ============================================================================
split_boundaries AS (
    SELECT *
    FROM UNNEST([
        STRUCT(
            'train' AS data_split,
            UNIX_MICROS(TIMESTAMP('2020-11-02')) AS split_start,
            UNIX_MICROS(TIMESTAMP('2020-12-27')) AS split_end
        ),
        STRUCT(
            'tune',
            UNIX_MICROS(TIMESTAMP('2020-12-27')),
            UNIX_MICROS(TIMESTAMP('2021-01-10'))
        ),
        STRUCT(
            'calibration',
            UNIX_MICROS(TIMESTAMP('2021-01-10')),
            UNIX_MICROS(TIMESTAMP('2021-01-17'))
        ),
        STRUCT(
            'test',
            UNIX_MICROS(TIMESTAMP('2021-01-17')),
            UNIX_MICROS(TIMESTAMP('2021-02-01'))
        )
    ])
),

-- ============================================================================
-- 5. Assign sessions and apply prediction eligibility rules
-- ============================================================================
eligible AS (
    SELECT
        s.user_pseudo_id,
        s.ga_session_id,
        s.first_observed_ts,
        s.score_ts,
        s.first_purchase_ts,
        s.first_session_start_ts,

        b.data_split,
        o.bucket_events AS scoring_bucket_events,
        o.cumulative_events AS observed_event_count,

        s.score_ts + 1800000000 AS horizon_end_ts

    FROM session_landmarks s

    INNER JOIN split_boundaries b
        ON s.score_ts >= b.split_start
        AND s.score_ts < b.split_end

    INNER JOIN ordered_events o
        ON s.user_pseudo_id = o.user_pseudo_id
        AND s.ga_session_id = o.ga_session_id
        AND s.score_ts = o.event_timestamp

    CROSS JOIN source_boundary d

    WHERE s.first_observed_ts >=
        UNIX_MICROS(TIMESTAMP('2020-11-02'))

        AND (
            s.first_purchase_ts IS NULL
            OR s.first_purchase_ts > s.score_ts
        )

        AND s.score_ts + 1800000000 < b.split_end

        AND s.score_ts + 1800000000 <= d.last_observed_ts
)

-- ============================================================================
-- 6. Construct the final session cohort and future outcome
-- ============================================================================
SELECT
    user_pseudo_id,
    ga_session_id,

    first_observed_ts,
    score_ts,
    horizon_end_ts,

    TIMESTAMP_MICROS(first_observed_ts) AS first_observed_time,
    TIMESTAMP_MICROS(score_ts) AS score_time,
    TIMESTAMP_MICROS(horizon_end_ts) AS horizon_end_time,

    DATE(TIMESTAMP_MICROS(score_ts)) AS score_date,

    data_split,
    observed_event_count,
    scoring_bucket_events,

    SAFE_DIVIDE(
        score_ts - first_observed_ts, 1000000.0
    ) AS elapsed_seconds_at_score,

    IF(
        first_session_start_ts IS NOT NULL
        AND first_session_start_ts <= score_ts,
        1, 0
    ) AS session_start_observed_at_score,

    IF(
        first_purchase_ts > score_ts
        AND first_purchase_ts <= horizon_end_ts,
        1, 0
    ) AS y_purchase_30m

FROM eligible;
