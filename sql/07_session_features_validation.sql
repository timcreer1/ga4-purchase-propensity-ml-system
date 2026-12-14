WITH feature_keys AS (
    SELECT
        user_pseudo_id,
        ga_session_id,
        COUNT(*) AS n_records
    FROM `ga4-project-490603.ga4_propensity_ml.session_features`
    GROUP BY user_pseudo_id, ga_session_id
)

SELECT
    COUNT(*) AS total_joined_rows,

    COUNTIF(f.user_pseudo_id IS NULL)
        AS missing_feature_rows,

    COUNTIF(c.user_pseudo_id IS NULL)
        AS additional_feature_rows,

    (
        SELECT COUNTIF(n_records > 1)
        FROM feature_keys
    ) AS duplicate_feature_keys,

    COUNTIF(f.n_events != c.observed_event_count)
        AS event_count_mismatches,

    COUNTIF(f.score_ts != c.score_ts)
        AS scoring_time_mismatches,

    COUNTIF(f.data_split != c.data_split)
        AS partition_mismatches,

    COUNTIF(
        f.feature_min_event_ts IS NULL
        OR f.feature_min_event_ts != c.first_observed_ts
    ) AS invalid_first_event_time,

    COUNTIF(
        f.feature_max_event_ts IS NULL
        OR f.feature_max_event_ts != c.score_ts
    ) AS invalid_last_event_time,

    COUNTIF(f.feature_max_event_ts > c.score_ts)
        AS future_event_violations,

    COUNTIF(f.item_max_event_ts > c.score_ts)
        AS future_item_violations,

    COUNTIF(f.observed_purchase_events != 0)
        AS observed_purchase_violations,

    COUNTIF(
        f.n_distinct_event_names > f.n_events
    ) AS invalid_distinct_event_counts,

    COUNTIF(
        f.n_distinct_items > f.n_item_rows
        OR f.n_distinct_item_categories > f.n_item_rows
    ) AS invalid_item_counts,

    COUNTIF(
        f.n_items_with_price > f.n_item_rows
    ) AS invalid_price_counts,

    COUNTIF(
        f.t_view_to_cart_sec < 0
        OR f.t_cart_to_checkout_sec < 0
        OR f.t_checkout_to_shipping_sec < 0
        OR f.t_shipping_to_payment_sec < 0
    ) AS negative_transition_times

FROM `ga4-project-490603.ga4_propensity_ml.session_cohort` c

FULL OUTER JOIN
    `ga4-project-490603.ga4_propensity_ml.session_features` f
    ON c.user_pseudo_id = f.user_pseudo_id
    AND c.ga_session_id = f.ga_session_id;