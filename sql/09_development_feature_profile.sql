SELECT
    data_split,

    COUNT(*) AS n_sessions,

    ROUND(AVG(n_events), 3) AS mean_events,
    MIN(n_events) AS min_events,
    MAX(n_events) AS max_events,

    ROUND(AVG(elapsed_seconds_at_score), 3)
        AS mean_elapsed_seconds,

    ROUND(APPROX_QUANTILES(
        elapsed_seconds_at_score, 100
    )[OFFSET(50)], 3) AS median_elapsed_seconds,

    ROUND(APPROX_QUANTILES(
        elapsed_seconds_at_score, 100
    )[OFFSET(95)], 3) AS p95_elapsed_seconds,

    ROUND(AVG(reached_view_item) * 100, 3)
        AS reached_product_view_pct,

    ROUND(AVG(reached_add_to_cart) * 100, 3)
        AS reached_cart_pct,

    ROUND(AVG(reached_begin_checkout) * 100, 3)
        AS reached_checkout_pct,

    ROUND(AVG(has_item_activity) * 100, 3)
        AS item_activity_pct,

    ROUND(AVG(n_item_rows), 3) AS mean_item_rows,

    COUNTIF(ga_session_number IS NULL)
        AS missing_session_number,

    COUNTIF(avg_item_price IS NULL)
        AS missing_avg_item_price,

    COUNTIF(engagement_time_msec_sum < 0)
        AS negative_engagement,

    COUNTIF(ga_session_number <= 0)
        AS invalid_session_number,

    COUNTIF(avg_item_price < 0 OR max_item_price < 0)
        AS negative_item_price,

    ROUND(100 * SAFE_DIVIDE(
        COUNTIF(channel_source = '(not set)'), COUNT(*)
    ), 3) AS missing_source_pct,

    ROUND(100 * SAFE_DIVIDE(
        COUNTIF(channel_medium = '(not set)'), COUNT(*)
    ), 3) AS missing_medium_pct,

    COUNT(DISTINCT device_category)
        AS distinct_device_categories,

    COUNT(DISTINCT geo_country)
        AS distinct_countries,

    COUNT(DISTINCT channel_source)
        AS distinct_sources

FROM `ga4-project-490603.ga4_propensity_ml.session_features`

WHERE data_split IN ('train', 'tune', 'calibration')

GROUP BY data_split

ORDER BY CASE data_split
    WHEN 'train' THEN 1
    WHEN 'tune' THEN 2
    WHEN 'calibration' THEN 3
END;