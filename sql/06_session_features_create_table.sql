
-- ============================================================================
-- 1. Select only events observable at the prediction timestamp
-- ============================================================================
CREATE TABLE `ga4-project-490603.ga4_propensity_ml.session_features` AS

WITH observed_events AS (
    SELECT
        c.user_pseudo_id,
        c.ga_session_id,
        e.event_timestamp,
        e.event_name,
        e.ga_session_number,
        e.engagement_time_msec,
        e.device_category,
        e.device_os,
        e.device_browser,
        e.geo_country,
        e.geo_region,
        e.ep_source,
        e.ep_medium,
        e.items

    FROM `ga4-project-490603.ga4_propensity_ml.session_cohort` c

    INNER JOIN `ga4-project-490603.ga4_capstone.events_base` e
        ON c.user_pseudo_id = e.user_pseudo_id
        AND c.ga_session_id = e.ga_session_id
        AND e.event_timestamp >= c.first_observed_ts
        AND e.event_timestamp <= c.score_ts
),

-- ============================================================================
-- 2. Aggregate session behaviour and funnel activity
-- ============================================================================
event_features AS (
    SELECT
        user_pseudo_id,
        ga_session_id,

        MIN(event_timestamp) AS feature_min_event_ts,
        MAX(event_timestamp) AS feature_max_event_ts,

        COUNT(*) AS n_events,
        COUNT(DISTINCT event_name) AS n_distinct_event_names,

        SUM(COALESCE(engagement_time_msec, 0))
            AS engagement_time_msec_sum,

        COUNTIF(engagement_time_msec IS NOT NULL)
            AS n_events_with_engagement,

        COUNTIF(event_name = 'page_view') AS n_page_views,
        COUNTIF(event_name = 'view_item_list') AS n_item_list_views,
        COUNTIF(event_name = 'view_item') AS n_product_views,
        COUNTIF(event_name = 'select_item') AS n_item_selections,
        COUNTIF(event_name = 'add_to_cart') AS n_cart_additions,
        COUNTIF(event_name = 'remove_from_cart') AS n_cart_removals,
        COUNTIF(event_name = 'begin_checkout') AS n_checkout_events,
        COUNTIF(event_name = 'add_shipping_info') AS n_shipping_events,
        COUNTIF(event_name = 'add_payment_info') AS n_payment_events,

        COUNTIF(event_name = 'purchase')
            AS observed_purchase_events,

        MIN(IF(event_name = 'view_item', event_timestamp, NULL))
            AS first_view_ts,

        MIN(IF(event_name = 'add_to_cart', event_timestamp, NULL))
            AS first_cart_ts,

        MIN(IF(event_name = 'begin_checkout', event_timestamp, NULL))
            AS first_checkout_ts,

        MIN(IF(event_name = 'add_shipping_info', event_timestamp, NULL))
            AS first_shipping_ts,

        MIN(IF(event_name = 'add_payment_info', event_timestamp, NULL))
            AS first_payment_ts

    FROM observed_events
    GROUP BY user_pseudo_id, ga_session_id
),

-- ============================================================================
-- 3. Extract observable customer and contextual information
-- ============================================================================
context_features AS (
    SELECT
        user_pseudo_id,
        ga_session_id,

        ARRAY_AGG(
            ga_session_number IGNORE NULLS
            ORDER BY event_timestamp, ga_session_number
            LIMIT 1
        )[SAFE_OFFSET(0)] AS ga_session_number,

        ARRAY_AGG(
            NULLIF(TRIM(device_category), '') IGNORE NULLS
            ORDER BY event_timestamp, device_category
            LIMIT 1
        )[SAFE_OFFSET(0)] AS device_category,

        ARRAY_AGG(
            NULLIF(TRIM(device_os), '') IGNORE NULLS
            ORDER BY event_timestamp, device_os
            LIMIT 1
        )[SAFE_OFFSET(0)] AS device_os,

        ARRAY_AGG(
            NULLIF(TRIM(device_browser), '') IGNORE NULLS
            ORDER BY event_timestamp, device_browser
            LIMIT 1
        )[SAFE_OFFSET(0)] AS device_browser,

        ARRAY_AGG(
            NULLIF(TRIM(geo_country), '') IGNORE NULLS
            ORDER BY event_timestamp, geo_country
            LIMIT 1
        )[SAFE_OFFSET(0)] AS geo_country,

        ARRAY_AGG(
            NULLIF(TRIM(geo_region), '') IGNORE NULLS
            ORDER BY event_timestamp, geo_region
            LIMIT 1
        )[SAFE_OFFSET(0)] AS geo_region,

        ARRAY_AGG(
            NULLIF(TRIM(ep_source), '') IGNORE NULLS
            ORDER BY event_timestamp, ep_source
            LIMIT 1
        )[SAFE_OFFSET(0)] AS channel_source,

        ARRAY_AGG(
            NULLIF(TRIM(ep_medium), '') IGNORE NULLS
            ORDER BY event_timestamp, ep_medium
            LIMIT 1
        )[SAFE_OFFSET(0)] AS channel_medium

    FROM observed_events
    GROUP BY user_pseudo_id, ga_session_id
),

-- ============================================================================
-- 4. Aggregate item activity separately to preserve event grain
-- ============================================================================
item_features AS (
    SELECT
        e.user_pseudo_id,
        e.ga_session_id,

        MAX(e.event_timestamp) AS item_max_event_ts,

        COUNT(*) AS n_item_rows,

        COUNT(DISTINCT COALESCE(
            NULLIF(TRIM(i.item_id), ''),
            NULLIF(TRIM(i.item_name), '')
        )) AS n_distinct_items,

        COUNT(DISTINCT NULLIF(TRIM(i.item_category), ''))
            AS n_distinct_item_categories,

        AVG(SAFE_CAST(i.price AS FLOAT64))
            AS avg_item_price,

        MAX(SAFE_CAST(i.price AS FLOAT64))
            AS max_item_price,

        COUNTIF(i.price IS NOT NULL)
            AS n_items_with_price,

        SUM(COALESCE(i.quantity, 1))
            AS item_quantity_sum

    FROM observed_events e
    CROSS JOIN UNNEST(e.items) AS i

    GROUP BY e.user_pseudo_id, e.ga_session_id
)

-- ============================================================================
-- 5. Construct the final point-in-time feature table
-- ============================================================================
SELECT
    -- Identifiers and audit metadata
    c.user_pseudo_id,
    c.ga_session_id,
    c.data_split,
    c.score_ts,
    c.score_time,
    c.score_date,

    e.feature_min_event_ts,
    e.feature_max_event_ts,
    i.item_max_event_ts,
    e.observed_purchase_events,

    -- Session engagement
    e.n_events,
    e.n_distinct_event_names,
    c.elapsed_seconds_at_score,
    c.scoring_bucket_events,
    c.session_start_observed_at_score,

    e.engagement_time_msec_sum,
    e.n_events_with_engagement,

    SAFE_DIVIDE(e.n_events, e.n_distinct_event_names)
        AS events_per_event_type,

    SAFE_DIVIDE(e.engagement_time_msec_sum, e.n_events)
        AS engagement_time_per_event,

    -- Event activity
    e.n_page_views,
    e.n_item_list_views,
    e.n_product_views,
    e.n_item_selections,
    e.n_cart_additions,
    e.n_cart_removals,
    e.n_checkout_events,
    e.n_shipping_events,
    e.n_payment_events,

    -- Funnel progression
    IF(e.first_view_ts IS NOT NULL, 1, 0)
        AS reached_view_item,

    IF(e.first_cart_ts IS NOT NULL, 1, 0)
        AS reached_add_to_cart,

    IF(e.first_checkout_ts IS NOT NULL, 1, 0)
        AS reached_begin_checkout,

    IF(e.first_shipping_ts IS NOT NULL, 1, 0)
        AS reached_add_shipping_info,

    IF(e.first_payment_ts IS NOT NULL, 1, 0)
        AS reached_add_payment_info,

    -- Funnel transition times
    CASE
        WHEN e.first_cart_ts > e.first_view_ts
        THEN SAFE_DIVIDE(
            e.first_cart_ts - e.first_view_ts, 1000000.0
        )
    END AS t_view_to_cart_sec,

    CASE
        WHEN e.first_checkout_ts > e.first_cart_ts
        THEN SAFE_DIVIDE(
            e.first_checkout_ts - e.first_cart_ts, 1000000.0
        )
    END AS t_cart_to_checkout_sec,

    CASE
        WHEN e.first_shipping_ts > e.first_checkout_ts
        THEN SAFE_DIVIDE(
            e.first_shipping_ts - e.first_checkout_ts, 1000000.0
        )
    END AS t_checkout_to_shipping_sec,

    CASE
        WHEN e.first_payment_ts > e.first_shipping_ts
        THEN SAFE_DIVIDE(
            e.first_payment_ts - e.first_shipping_ts, 1000000.0
        )
    END AS t_shipping_to_payment_sec,

    -- Item activity
    COALESCE(i.n_item_rows, 0) AS n_item_rows,
    COALESCE(i.n_distinct_items, 0) AS n_distinct_items,

    COALESCE(i.n_distinct_item_categories, 0)
        AS n_distinct_item_categories,

    i.avg_item_price,
    i.max_item_price,

    COALESCE(i.n_items_with_price, 0) AS n_items_with_price,
    COALESCE(i.item_quantity_sum, 0) AS item_quantity_sum,

    IF(COALESCE(i.n_item_rows, 0) > 0, 1, 0)
        AS has_item_activity,

    COALESCE(SAFE_DIVIDE(
        i.n_item_rows, i.n_distinct_items
    ), 0) AS item_rows_per_distinct_item,

    -- Customer context
    x.ga_session_number,

    CASE
        WHEN x.ga_session_number IS NULL THEN NULL
        WHEN x.ga_session_number > 1 THEN 1
        ELSE 0
    END AS is_returning_customer,

    -- Device and geography
    COALESCE(x.device_category, '(not set)') AS device_category,
    COALESCE(x.device_os, '(not set)') AS device_os,
    COALESCE(x.device_browser, '(not set)') AS device_browser,
    COALESCE(x.geo_country, '(not set)') AS geo_country,
    COALESCE(x.geo_region, '(not set)') AS geo_region,

    -- Observed acquisition context
    COALESCE(x.channel_source, '(not set)') AS channel_source,
    COALESCE(x.channel_medium, '(not set)') AS channel_medium,

    -- Temporal features
    EXTRACT(HOUR FROM c.score_time AT TIME ZONE 'UTC')
        AS score_hour,

    EXTRACT(DAYOFWEEK FROM c.score_time AT TIME ZONE 'UTC')
        AS score_day_of_week,

    IF(EXTRACT(DAYOFWEEK FROM c.score_time AT TIME ZONE 'UTC')
        IN (1, 7), 1, 0) AS is_weekend

FROM `ga4-project-490603.ga4_propensity_ml.session_cohort` c

INNER JOIN event_features e
    USING (user_pseudo_id, ga_session_id)

LEFT JOIN context_features x
    USING (user_pseudo_id, ga_session_id)

LEFT JOIN item_features i
    USING (user_pseudo_id, ga_session_id);
