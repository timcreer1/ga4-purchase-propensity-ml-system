WITH source_checks AS (
    SELECT
        c.user_pseudo_id,
        c.ga_session_id,

        COUNT(*) AS source_n_events,

        COUNTIF(e.event_name = 'view_item')
            AS source_product_views,

        COUNTIF(e.event_name = 'add_to_cart')
            AS source_cart_additions,

        COUNTIF(e.event_name = 'begin_checkout')
            AS source_checkout_events,

        SUM(COALESCE(ARRAY_LENGTH(e.items), 0))
            AS source_item_rows

    FROM `ga4-project-490603.ga4_propensity_ml.session_cohort` c

    INNER JOIN `ga4-project-490603.ga4_capstone.events_base` e
        ON c.user_pseudo_id = e.user_pseudo_id
        AND c.ga_session_id = e.ga_session_id
        AND e.event_timestamp BETWEEN
            c.first_observed_ts AND c.score_ts

    GROUP BY c.user_pseudo_id, c.ga_session_id
)

SELECT
    COUNT(*) AS sessions_checked,

    COUNTIF(s.source_n_events != f.n_events)
        AS event_count_mismatches,

    COUNTIF(s.source_product_views != f.n_product_views)
        AS product_view_mismatches,

    COUNTIF(s.source_cart_additions != f.n_cart_additions)
        AS cart_addition_mismatches,

    COUNTIF(s.source_checkout_events != f.n_checkout_events)
        AS checkout_event_mismatches,

    COUNTIF(s.source_item_rows != f.n_item_rows)
        AS item_count_mismatches

FROM source_checks s

INNER JOIN `ga4-project-490603.ga4_propensity_ml.session_features` f
    USING (user_pseudo_id, ga_session_id);