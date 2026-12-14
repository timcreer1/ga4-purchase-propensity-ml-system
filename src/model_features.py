#------------------------------------------------------------------------------
# Select model features from the original candidate schema
#------------------------------------------------------------------------------
from src.feature_schema import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    NUMERIC_GROUPS, CATEGORICAL_GROUPS, FORBIDDEN_FEATURES
)

# Remove constant, extremely sparse and unreliable features
EXCLUDED_FEATURES = {
    "n_cart_removals": "Constant training feature",
    "t_cart_to_checkout_sec": "Entirely missing in training",
    "t_shipping_to_payment_sec": "Entirely missing in training",
    "n_item_list_views": "Extremely sparse",
    "n_checkout_events": "Extremely sparse",
    "n_shipping_events": "Extremely sparse",
    "n_payment_events": "Extremely sparse",
    "reached_begin_checkout": "Extremely sparse",
    "reached_add_shipping_info": "Extremely sparse",
    "reached_add_payment_info": "Extremely sparse",
    "t_checkout_to_shipping_sec": "Extremely sparse",
    "item_quantity_sum": "Extreme quantity anomaly and redundant information"
}

MODEL_NUMERIC_FEATURES = [
    col for col in NUMERIC_FEATURES
    if col not in EXCLUDED_FEATURES
]

MODEL_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES.copy()

MODEL_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

MODEL_FEATURE_GROUPS = {
    group: [col for col in cols if col in MODEL_FEATURES]
    for group, cols in {
        **NUMERIC_GROUPS, **CATEGORICAL_GROUPS
    }.items()
}

MODEL_FEATURE_GROUPS = {
    group: cols for group, cols in MODEL_FEATURE_GROUPS.items()
    if cols
}

assert not set(MODEL_FEATURES) & FORBIDDEN_FEATURES
assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))
