#------------------------------------------------------------------------------
# Imports and model paths
#------------------------------------------------------------------------------
from pathlib import Path
from importlib.metadata import version
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from src.model_features import MODEL_FEATURES
from src.model_data import prepare_model_inputs

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models/selected"


#------------------------------------------------------------------------------
# Load and validate the frozen model artifact
#------------------------------------------------------------------------------
def load_model_artifact(model_dir=MODEL_DIR):

    model_dir = Path(model_dir)

    manifest = json.loads(
        (model_dir / "model_manifest.json").read_text()
    )

    path = model_dir / manifest["artifact"]

    checksum = hashlib.sha256(path.read_bytes()).hexdigest()

    if checksum != manifest["artifact_sha256"]:
        raise ValueError("Model artifact checksum mismatch")

    if not manifest["calibration_used"] or manifest["test_used"]:
        raise ValueError("Invalid model development history")

    for package, expected in manifest["library_versions"].items():

        if version(package) != expected:
            raise ValueError(f"Incompatible dependency: {package}")

    # Only load trusted, locally generated model artifacts
    artifact = joblib.load(path)

    if artifact["feature_columns"] != MODEL_FEATURES:
        raise ValueError("Unexpected model feature schema")

    if artifact["feature_columns"] != manifest["feature_columns"]:
        raise ValueError("Manifest feature mismatch")

    if artifact["model_version"] != manifest["model_version"]:
        raise ValueError("Model version mismatch")

    return artifact, manifest


#------------------------------------------------------------------------------
# Generate raw scores and calibrated probabilities
#------------------------------------------------------------------------------
def predict_probabilities(artifact, df):

    X = prepare_model_inputs(df, artifact["feature_columns"])

    if X.empty:
        raise ValueError("No observations supplied")

    raw = artifact["base_model"].predict_proba(X)[:, 1]
    calibrated = artifact["calibrated_model"].predict_proba(X)[:, 1]

    for probabilities in [raw, calibrated]:

        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite model predictions")

        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Invalid probability range")

    return pd.DataFrame({
        "raw_probability": raw,
        "purchase_probability": calibrated
    }, index=df.index)
