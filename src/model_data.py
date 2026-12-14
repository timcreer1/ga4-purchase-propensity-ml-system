#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import hashlib
import json

import db_dtypes
import numpy as np
import pandas as pd

from src.feature_schema import KEY_COLS, TARGET_COL, EXPORT_COLS
from src.model_features import (
    MODEL_FEATURES, MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/processed"

DEV_SPLITS = ["train", "tune", "calibration"]


#------------------------------------------------------------------------------
# Verify extracted file checksums
#------------------------------------------------------------------------------
def verify_data_files(data_dir=DATA_DIR):

    data_dir = Path(data_dir)

    metadata = json.loads(
        (data_dir / "extraction_metadata.json").read_text()
    )

    for file in metadata["files"]:

        path = data_dir / file["file"]

        if not path.exists():
            raise FileNotFoundError(path.name)

        checksum = hashlib.sha256(path.read_bytes()).hexdigest()

        if checksum != file["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")

    return metadata


#------------------------------------------------------------------------------
# Load selected development partitions
#------------------------------------------------------------------------------
def load_development_data(splits=("train", "tune"), data_dir=DATA_DIR):

    data_dir = Path(data_dir)
    splits = list(splits)

    if not splits or not set(splits).issubset(DEV_SPLITS):
        raise ValueError("Invalid development partitions")

    metadata = verify_data_files(data_dir)

    filters = [("data_split", "in", splits)]

    features = pd.read_parquet(
        data_dir / "development_features.parquet",
        filters=filters
    )

    labels = pd.read_parquet(
        data_dir / "development_labels.parquet",
        filters=filters
    )

    if list(features.columns) != EXPORT_COLS:
        raise ValueError("Unexpected feature schema")

    for name, df in [("features", features), ("labels", labels)]:

        if df[KEY_COLS].isna().any().any():
            raise ValueError(f"{name}: missing session keys")

        if df.duplicated(KEY_COLS).any():
            raise ValueError(f"{name}: duplicate session keys")

        if set(df["data_split"]) != set(splits):
            raise ValueError(f"{name}: unexpected partitions")

    df = features.merge(
        labels,
        on=KEY_COLS + ["data_split"],
        how="inner",
        validate="one_to_one"
    )

    if len(df) != len(features) or len(df) != len(labels):
        raise ValueError("Feature and label reconciliation failed")

    if not df[TARGET_COL].isin([0, 1]).all():
        raise ValueError("Invalid purchase labels")

    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Reconcile partition sizes and positive labels
    for split in splits:

        subset = df[df["data_split"].eq(split)]

        if len(subset) != metadata["expected_rows"][split]:
            raise ValueError(f"{split}: unexpected row count")

        if subset[TARGET_COL].sum() != metadata["expected_positives"][split]:
            raise ValueError(f"{split}: unexpected purchase count")

    return df.sort_values(
        ["score_ts"] + KEY_COLS
    ).reset_index(drop=True)


#------------------------------------------------------------------------------
# Prepare a consistent feature matrix
#------------------------------------------------------------------------------
def prepare_model_inputs(df, feature_cols=None):

    cols = MODEL_FEATURES if feature_cols is None else list(feature_cols)

    if not cols or not set(cols).issubset(MODEL_FEATURES):
        raise ValueError("Invalid model feature selection")

    if len(cols) != len(set(cols)):
        raise ValueError("Duplicate model features")

    missing = [col for col in cols if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = df[cols].copy()

    # Convert nullable BigQuery/Pandas numerical types to standard floats
    for col in MODEL_NUMERIC_FEATURES:

        if col in X.columns:

            X[col] = pd.to_numeric(
                X[col], errors="raise"
            ).astype("float64")

            if np.isinf(X[col]).any():
                raise ValueError(f"Infinite values detected: {col}")

    # Standardise categorical values while preserving missing values
    for col in MODEL_CATEGORICAL_FEATURES:

        if col in X.columns:

            s = X[col].astype("string")
            X[col] = s.astype(object).where(s.notna(), np.nan)

    return X


#------------------------------------------------------------------------------
# Extract model inputs and outcome labels
#------------------------------------------------------------------------------
def get_xy(df, feature_cols=None):

    X = prepare_model_inputs(df, feature_cols)
    y = df[TARGET_COL].astype(int).to_numpy()

    return X, y
