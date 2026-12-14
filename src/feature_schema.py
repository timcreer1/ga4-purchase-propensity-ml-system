#------------------------------------------------------------------------------
# Identifiers and prediction metadata
#------------------------------------------------------------------------------
KEY_COLS = ["user_pseudo_id", "ga_session_id"]

META_COLS = KEY_COLS + [
    "data_split", "score_ts", "score_time", "score_date"
]

AUDIT_COLS = [
    "feature_min_event_ts", "feature_max_event_ts",
    "item_max_event_ts", "observed_purchase_events"
]

TARGET_COL = "y_purchase_30m"


#------------------------------------------------------------------------------
# Numerical feature groups
#------------------------------------------------------------------------------
NUMERIC_GROUPS = {
    "session_engagement": [
        "n_events", "n_distinct_event_names",
        "elapsed_seconds_at_score", "scoring_bucket_events",
        "session_start_observed_at_score",
        "engagement_time_msec_sum", "n_events_with_engagement",
        "events_per_event_type", "engagement_time_per_event"
    ],
    "event_activity": [
        "n_page_views", "n_item_list_views", "n_product_views",
        "n_item_selections", "n_cart_additions", "n_cart_removals",
        "n_checkout_events", "n_shipping_events", "n_payment_events"
    ],
    "funnel_progression": [
        "reached_view_item", "reached_add_to_cart",
        "reached_begin_checkout", "reached_add_shipping_info",
        "reached_add_payment_info"
    ],
    "funnel_timing": [
        "t_view_to_cart_sec", "t_cart_to_checkout_sec",
        "t_checkout_to_shipping_sec", "t_shipping_to_payment_sec"
    ],
    "item_activity": [
        "n_item_rows", "n_distinct_items",
        "n_distinct_item_categories", "avg_item_price",
        "max_item_price", "n_items_with_price",
        "item_quantity_sum", "has_item_activity",
        "item_rows_per_distinct_item"
    ],
    "customer_context": [
        "ga_session_number", "is_returning_customer"
    ],
    "temporal": [
        "score_hour", "score_day_of_week", "is_weekend"
    ]
}


#------------------------------------------------------------------------------
# Categorical feature groups
#------------------------------------------------------------------------------
CATEGORICAL_GROUPS = {
    "device": [
        "device_category", "device_os", "device_browser"
    ],
    "geography": [
        "geo_country", "geo_region"
    ],
    "acquisition": [
        "channel_source", "channel_medium"
    ]
}


#------------------------------------------------------------------------------
# Combined feature schema
#------------------------------------------------------------------------------
NUMERIC_FEATURES = [
    col for cols in NUMERIC_GROUPS.values() for col in cols
]

CATEGORICAL_FEATURES = [
    col for cols in CATEGORICAL_GROUPS.values() for col in cols
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXPORT_COLS = META_COLS + AUDIT_COLS + FEATURE_COLS

FORBIDDEN_FEATURES = set(
    META_COLS + AUDIT_COLS + [
        TARGET_COL, "first_purchase_ts", "horizon_end_ts",
        "horizon_end_time", "reached_purchase", "purchase_revenue"
    ]
)
