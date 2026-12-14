-- Inspect monthly event coverage and source data quality
SELECT
    SUBSTR(event_date, 1, 6) AS event_month,
    MIN(event_date) AS first_event_date,
    MAX(event_date) AS last_event_date,
    COUNT(DISTINCT event_date) AS observed_days,

    COUNT(*) AS n_events,
    COUNT(DISTINCT user_pseudo_id) AS n_users,

    MIN(event_time) AS first_event_time,
    MAX(event_time) AS last_event_time,

    COUNTIF(user_pseudo_id IS NULL OR TRIM(user_pseudo_id) = '') AS missing_user_id,
    COUNTIF(ga_session_id IS NULL) AS missing_session_id,
    COUNTIF(event_timestamp IS NULL) AS missing_timestamp,
    COUNTIF(event_name IS NULL) AS missing_event_name,

    COUNTIF(event_name = 'session_start') AS session_start_events,
    COUNTIF(event_name = 'view_item') AS view_item_events,
    COUNTIF(event_name = 'add_to_cart') AS add_to_cart_events,
    COUNTIF(event_name = 'begin_checkout') AS begin_checkout_events,
    COUNTIF(event_name = 'purchase') AS purchase_events

FROM `ga4-project-490603.ga4_capstone.events_base`
GROUP BY event_month
ORDER BY event_month;