#------------------------------------------------------------------------------
# Imports and paths
#------------------------------------------------------------------------------
from pathlib import Path
from io import BytesIO
import hashlib
import json

import pandas as pd

from src.model_features import MODEL_FEATURES, MODEL_CATEGORICAL_FEATURES
from src.input_schema import SessionFeatures, MAX_BATCH_SIZE

PROJECT_DIR = Path(__file__).resolve().parents[1]
ASSET_DIR = PROJECT_DIR / "assets/results"
SAMPLE_DIR = PROJECT_DIR / "data/samples"

SCENARIOS = [
    "Browsing only",
    "Product viewed",
    "Product added to cart"
]


#------------------------------------------------------------------------------
# Construct valid synthetic session examples
#------------------------------------------------------------------------------
def get_scenarios():

    sample = json.loads(
        (SAMPLE_DIR / "example_session.json").read_text()
    )

    browsing = {
        **sample,
        "n_product_views": 0,
        "reached_view_item": 0,
        "n_item_rows": 0,
        "n_distinct_items": 0,
        "n_distinct_item_categories": 0,
        "avg_item_price": None,
        "max_item_price": None,
        "n_items_with_price": 0,
        "has_item_activity": 0,
        "item_rows_per_distinct_item": 0.0
    }

    cart = {
        **sample,
        "n_distinct_event_names": 5,
        "events_per_event_type": 1.0,
        "n_page_views": 1,
        "n_cart_additions": 1,
        "reached_add_to_cart": 1,
        "t_view_to_cart_sec": 5.0,
        "n_item_rows": 2,
        "n_items_with_price": 2,
        "item_rows_per_distinct_item": 2.0
    }

    scenarios = {
        "Browsing only": browsing,
        "Product viewed": sample,
        "Product added to cart": cart
    }

    for row in scenarios.values():
        SessionFeatures.model_validate(row)

    return scenarios


#------------------------------------------------------------------------------
# Modify synthetic session context
#------------------------------------------------------------------------------
def build_session(scenario, elapsed, session_number,
                  device, hour, day, country, region, source, medium):

    row = get_scenarios()[scenario].copy()

    device_profiles = {
        "desktop": ("Macintosh", "Chrome"),
        "mobile": ("Android", "Chrome"),
        "tablet": ("iOS", "Safari")
    }

    os, browser = device_profiles[device]

    row.update({
        "elapsed_seconds_at_score": float(elapsed),
        "ga_session_number": int(session_number),
        "is_returning_customer": int(session_number > 1),
        "device_category": device,
        "device_os": os,
        "device_browser": browser,
        "score_hour": int(hour),
        "score_day_of_week": int(day),
        "is_weekend": int(day in [1, 7]),
        "geo_country": country,
        "geo_region": region,
        "channel_source": source,
        "channel_medium": medium
    })

    if row["reached_add_to_cart"]:
        row["t_view_to_cart_sec"] = min(5.0, elapsed)

    return SessionFeatures.model_validate(row)


#------------------------------------------------------------------------------
# Validate uploaded batch files
#------------------------------------------------------------------------------
def read_batch_csv(content):

    df = pd.read_csv(
        BytesIO(content),
        nrows=MAX_BATCH_SIZE + 1,
        dtype={col: "string" for col in MODEL_CATEGORICAL_FEATURES},
        keep_default_na=False,
        na_values=[""]
    )

    if df.empty:
        raise ValueError("The CSV contains no session records")

    if len(df) > MAX_BATCH_SIZE:
        raise ValueError("A maximum of 1,000 sessions is supported")

    missing = set(MODEL_FEATURES) - set(df.columns)
    extra = set(df.columns) - set(MODEL_FEATURES)

    if missing or extra:
        raise ValueError(
            f"Missing columns: {sorted(missing)}; "
            f"Unexpected columns: {sorted(extra)}"
        )

    return df[MODEL_FEATURES]


#------------------------------------------------------------------------------
# Validate aggregate result files
#------------------------------------------------------------------------------
def load_demo_results(artifact_sha256):

    metadata = json.loads(
        (ASSET_DIR / "results_manifest.json").read_text()
    )

    if metadata["artifact_sha256"] != artifact_sha256:
        raise ValueError("Demonstration results do not match the model")

    tables = {}

    for file in metadata["files"]:

        path = ASSET_DIR / file["file"]

        checksum = hashlib.sha256(path.read_bytes()).hexdigest()

        if checksum != file["sha256"]:
            raise ValueError(f"Result checksum mismatch: {path.name}")

        df = pd.read_csv(path)

        if len(df) != file["rows"]:
            raise ValueError(f"Result row count mismatch: {path.name}")

        tables[path.stem] = df

    return tables, metadata
