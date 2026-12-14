-- ============================================================================
-- 1. Extract valid event records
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
        AND event_timestamp < UNIX_MICROS(TIMESTAMP('2021-02-01'))
),

source_boundary AS (
    SELECT MAX(event_timestamp) AS last_observed_ts
    FROM base
),

-- ============================================================================
-- 2. Construct timestamp buckets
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
-- 3. Establish one scoring timestamp per session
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
-- 4. Define chronological partition boundaries
-- ============================================================================
split_boundaries AS (
    SELECT
        'train' AS data_split,
        UNIX_MICROS(TIMESTAMP('2020-11-02')) AS split_start,
        UNIX_MICROS(TIMESTAMP('2020-12-27')) AS split_end

    UNION ALL

    SELECT
        'tune',
        UNIX_MICROS(TIMESTAMP('2020-12-27')),
        UNIX_MICROS(TIMESTAMP('2021-01-10'))

    UNION ALL

    SELECT
        'calibration',
        UNIX_MICROS(TIMESTAMP('2021-01-10')),
        UNIX_MICROS(TIMESTAMP('2021-01-17'))

    UNION ALL

    SELECT
        'test',
        UNIX_MICROS(TIMESTAMP('2021-01-17')),
        UNIX_MICROS(TIMESTAMP('2021-02-01'))
),

-- ============================================================================
-- 5. Assign sessions using their scoring timestamp
-- ============================================================================
assigned AS (
    SELECT
        s.*,
        b.data_split,
        b.split_end,
        o.bucket_events,
        o.cumulative_events AS observed_event_count,
        s.score_ts + 1800000000 AS horizon_end_ts,
        d.last_observed_ts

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
),

-- ============================================================================
-- 6. Apply prediction eligibility rules
-- ============================================================================
eligibility AS (
    SELECT
        *,

        CASE
            WHEN first_purchase_ts <= score_ts
                THEN 'already_purchased'

            WHEN horizon_end_ts >= split_end
                THEN 'crosses_split_boundary'

            WHEN horizon_end_ts > last_observed_ts
                THEN 'incomplete_source_horizon'

            ELSE 'eligible'
        END AS eligibility_status

    FROM assigned
),

-- ============================================================================
-- 7. Construct future purchase labels
-- ============================================================================
labelled AS (
    SELECT
        *,

        CASE
            WHEN eligibility_status != 'eligible' THEN NULL

            WHEN first_purchase_ts > score_ts
                AND first_purchase_ts <= horizon_end_ts
                THEN 1

            ELSE 0
        END AS y_purchase_30m

    FROM eligibility
)

-- ============================================================================
-- 8. Validate temporal partition sizes and outcome coverage
-- ============================================================================
SELECT
    data_split,

    COUNT(*) AS landmark_sessions,

    COUNTIF(eligibility_status = 'already_purchased')
        AS already_purchased,

    COUNTIF(eligibility_status = 'crosses_split_boundary')
        AS crosses_split_boundary,

    COUNTIF(eligibility_status = 'incomplete_source_horizon')
        AS incomplete_source_horizon,

    COUNTIF(eligibility_status = 'eligible')
        AS eligible_sessions,

    COUNT(DISTINCT IF(
        eligibility_status = 'eligible',
        user_pseudo_id,
        NULL
    )) AS eligible_users,

    COUNTIF(
        eligibility_status = 'eligible'
        AND bucket_events > 1
    ) AS eligible_tied_timestamp,

    COUNTIF(
        eligibility_status = 'eligible'
        AND observed_event_count > 5
    ) AS eligible_above_five_events,

    COUNTIF(
        eligibility_status = 'eligible'
        AND (
            first_session_start_ts IS NULL
            OR first_session_start_ts > score_ts
        )
    ) AS no_session_start_at_score,

    -- Keep final test outcomes concealed during model development
    CASE
        WHEN data_split != 'test'
        THEN COUNTIF(y_purchase_30m = 1)
    END AS positive_labels,

    CASE
        WHEN data_split != 'test'
        THEN COUNTIF(y_purchase_30m = 0)
    END AS negative_labels,

    CASE
        WHEN data_split != 'test'
        THEN ROUND(100 * SAFE_DIVIDE(
            COUNTIF(y_purchase_30m = 1),
            COUNTIF(eligibility_status = 'eligible')
        ), 4)
    END AS purchase_rate_pct,

    TIMESTAMP_MICROS(MIN(IF(
        eligibility_status = 'eligible', score_ts, NULL
    ))) AS first_eligible_score_time,

    TIMESTAMP_MICROS(MAX(IF(
        eligibility_status = 'eligible', score_ts, NULL
    ))) AS last_eligible_score_time

FROM labelled
GROUP BY data_split

ORDER BY CASE data_split
    WHEN 'train' THEN 1
    WHEN 'tune' THEN 2
    WHEN 'calibration' THEN 3
    WHEN 'test' THEN 4
END;