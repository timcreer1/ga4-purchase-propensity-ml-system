-- Validate session uniqueness and prediction timing
WITH session_keys AS (
    SELECT
        user_pseudo_id,
        ga_session_id,
        COUNT(*) AS n_records
    FROM `ga4-project-490603.ga4_propensity_ml.session_cohort`
    GROUP BY user_pseudo_id, ga_session_id
)

SELECT
    COUNT(*) AS total_sessions,

    COUNTIF(
        user_pseudo_id IS NULL OR ga_session_id IS NULL
    ) AS missing_session_keys,

    (
        SELECT COUNTIF(n_records > 1)
        FROM session_keys
    ) AS duplicate_session_keys,

    COUNTIF(observed_event_count < 5)
        AS invalid_event_counts,

    COUNTIF(scoring_bucket_events < 1)
        AS invalid_scoring_buckets,

    COUNTIF(
        observed_event_count - scoring_bucket_events >= 5
    ) AS invalid_landmark,

    COUNTIF(score_ts < first_observed_ts)
        AS invalid_scoring_time,

    COUNTIF(horizon_end_ts - score_ts != 1800000000)
        AS invalid_prediction_horizon,

    COUNTIF(elapsed_seconds_at_score < 0)
        AS negative_elapsed_time,

    COUNTIF(
        y_purchase_30m IS NULL
        OR y_purchase_30m NOT IN (0, 1)
    ) AS invalid_labels,

    COUNTIF(
        data_split IS NULL
        OR data_split NOT IN (
            'train', 'tune', 'calibration', 'test'
        )
    ) AS invalid_data_split

FROM `ga4-project-490603.ga4_propensity_ml.session_cohort`;