#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json

import joblib
import pandas as pd

from src.feature_schema import TARGET_COL
from src.model_data import load_development_data, get_xy, verify_data_files
from src.calibration import fit_sigmoid_calibrator, calibration_table
from src.evaluation import calculate_metrics, calculate_ranking_metrics

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs/tables"
MODEL_DIR = PROJECT_DIR / "models/selected"


#------------------------------------------------------------------------------
# Verify the frozen model and data versions
#------------------------------------------------------------------------------
def load_frozen_model():

    manifest = json.loads(
        (MODEL_DIR / "selection_manifest.json").read_text()
    )

    model_path = MODEL_DIR / "selected_model.joblib"

    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()

    if checksum != manifest["model_sha256"]:
        raise ValueError("Selected model checksum mismatch")

    metadata = verify_data_files()

    data_checksums = {
        f["file"]: f["sha256"] for f in metadata["files"]
    }

    if data_checksums != manifest["data_sha256"]:
        raise ValueError("Development data changed after model selection")

    if manifest["calibration_used"] or manifest["test_used"]:
        raise ValueError("Invalid model selection history")

    # Load only our locally generated, verified artifact
    return joblib.load(model_path), manifest


#------------------------------------------------------------------------------
# Calibrate the frozen model using the calibration partition only
#------------------------------------------------------------------------------
def main():

    model, manifest = load_frozen_model()

    cal_df = load_development_data(
        splits=["calibration"]
    )

    feature_cols = manifest["feature_columns"]

    X_cal, y_cal = get_xy(cal_df, feature_cols)

    print("\n" + "-" * 78)
    print("PROBABILITY CALIBRATION")
    print("-" * 78)

    print("Selected model:", manifest["selected_model"])
    print("Calibration features:", X_cal.shape)
    print("Calibration positives:", y_cal.sum())
    print("Observed prevalence:", y_cal.mean())

    calibrator = fit_sigmoid_calibrator(model, X_cal, y_cal)

    predictions = {
        "uncalibrated": model.predict_proba(X_cal)[:, 1],
        "sigmoid_calibrated": calibrator.predict_proba(X_cal)[:, 1]
    }

    metrics_rows = []
    reliability_frames = []
    ranking_frames = []

    for name, probabilities in predictions.items():

        metrics_rows.append(
            calculate_metrics(
                y_cal, probabilities, name, "calibration"
            )
        )

        reliability_frames.append(
            calibration_table(y_cal, probabilities, name)
        )

        ranking_frames.append(
            calculate_ranking_metrics(
                y_cal, probabilities, name, "calibration"
            )
        )

    metrics_df = pd.DataFrame(metrics_rows)
    reliability_df = pd.concat(reliability_frames, ignore_index=True)
    ranking_df = pd.concat(ranking_frames, ignore_index=True)

    metrics_df.to_csv(
        OUTPUT_DIR / "calibration_metrics.csv", index=False
    )

    reliability_df.to_csv(
        OUTPUT_DIR / "calibration_reliability.csv", index=False
    )

    ranking_df.to_csv(
        OUTPUT_DIR / "calibration_ranking_metrics.csv", index=False
    )

    #----------------------------------------------------------------------
    # Package the complete fitted inference components
    #----------------------------------------------------------------------
    artifact = {
        "model_version": "1.0.0",
        "model_name": manifest["selected_model"],
        "base_model": model,
        "calibrated_model": calibrator,
        "feature_columns": feature_cols,
        "target_column": TARGET_COL,
        "prediction_horizon_minutes": 30,
        "minimum_observed_events": 5
    }

    artifact_path = MODEL_DIR / "purchase_propensity_v1.joblib"

    joblib.dump(artifact, artifact_path, compress=3)

    final_manifest = {
        **manifest,
        "model_version": "1.0.0",
        "calibration_used": True,
        "calibration_method": "sigmoid",
        "calibration_rows": len(X_cal),
        "calibration_positives": int(y_cal.sum()),
        "calibration_split": "calibration",
        "test_used": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact": artifact_path.name,
        "artifact_sha256": hashlib.sha256(
            artifact_path.read_bytes()
        ).hexdigest(),
        "library_versions": {
            package: version(package)
            for package in [
                "numpy", "pandas", "scikit-learn",
                "lightgbm", "joblib"
            ]
        }
    }

    (MODEL_DIR / "model_manifest.json").write_text(
        json.dumps(final_manifest, indent=2)
    )

    print("\nCalibration-set diagnostics:")
    print(metrics_df[[
        "model", "prevalence", "mean_prediction",
        "average_precision", "roc_auc",
        "brier_score", "log_loss"
    ]].round(6).to_string(index=False))

    print("\nSaved:", artifact_path.name)
    print("Model and calibration frozen.")
    print("Final test partition not accessed.")
    print("Calibration metrics are fitted-set diagnostics only.")


if __name__ == "__main__":
    main()
