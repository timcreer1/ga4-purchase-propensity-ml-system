#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import hashlib
import json

import db_dtypes
import numpy as np
import pandas as pd

from src.feature_schema import KEY_COLS, TARGET_COL
from src.model_features import (
    MODEL_FEATURES, MODEL_NUMERIC_FEATURES
)
from src.model_data import (
    load_development_data, verify_data_files
)
from src.inference import (
    load_model_artifact, predict_probabilities
)
from src.monitoring import (
    CONFIG, build_numeric_profile, build_categorical_profile,
    assess_drift, check_data_quality, monitor_performance
)

from scripts.evaluate_holdout import load_holdout

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/processed"
PREDICTION_DIR = PROJECT_DIR / "outputs/predictions"
OUTPUT_DIR = PROJECT_DIR / "outputs/monitoring"


#------------------------------------------------------------------------------
# Verify historical batch predictions against offline evaluation
#------------------------------------------------------------------------------
def _checksum(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_replay_predictions(test_df, manifest):

    metadata = json.loads(
        (PREDICTION_DIR / "test_batch_predictions.metadata.json")
        .read_text()
    )

    path = PREDICTION_DIR / "test_batch_predictions.parquet"

    if metadata["artifact_sha256"] != manifest["artifact_sha256"]:
        raise ValueError("Prediction model version mismatch")

    if _checksum(path) != metadata["output_sha256"]:
        raise ValueError("Batch prediction checksum mismatch")

    if (
        _checksum(DATA_DIR / "test_features.parquet")
        != metadata["input_sha256"]
    ):
        raise ValueError("Batch input checksum mismatch")

    batch = pd.read_parquet(path)

    offline = pd.read_parquet(
        DATA_DIR / "test_predictions.parquet"
    )

    assert batch["model_version"].eq(manifest["model_version"]).all()

    comparison = batch.merge(
        offline[KEY_COLS + [
            "raw_probability", "purchase_probability"
        ]],
        on=KEY_COLS,
        how="inner",
        validate="one_to_one",
        suffixes=("_batch", "_offline")
    )

    if not len(comparison) == len(batch) == len(offline) == len(test_df):
        raise ValueError("Prediction key reconciliation failed")

    np.testing.assert_allclose(
        comparison["purchase_probability_batch"],
        comparison["purchase_probability_offline"],
        atol=1e-12, rtol=0
    )

    np.testing.assert_allclose(
        comparison["raw_model_score"],
        comparison["raw_probability"],
        atol=1e-12, rtol=0
    )

    df = test_df.merge(
        batch[KEY_COLS + [
            "raw_model_score", "purchase_probability"
        ]],
        on=KEY_COLS,
        how="inner",
        validate="one_to_one"
    )

    if len(df) != len(test_df):
        raise ValueError("Replay prediction reconciliation failed")

    print("Batch and offline prediction parity: PASS")
    print("Sessions reconciled:", len(df))

    return df


#------------------------------------------------------------------------------
# Build training feature and calibration prediction references
#------------------------------------------------------------------------------
def build_reference_profiles(train_df, cal_df, artifact):

    profiles = {}

    for col in MODEL_FEATURES:

        if col in MODEL_NUMERIC_FEATURES:

            profiles[col] = build_numeric_profile(
                train_df[col]
            )

        else:

            profiles[col] = build_categorical_profile(
                train_df[col]
            )

    # Monitor excluded item quantity separately
    profiles["item_quantity_sum"] = build_numeric_profile(
        train_df["item_quantity_sum"]
    )

    cal_predictions = predict_probabilities(
        artifact, cal_df
    )

    prediction_profile = build_numeric_profile(
        cal_predictions["purchase_probability"]
    )

    return profiles, prediction_profile


#------------------------------------------------------------------------------
# Execute monitoring for one historical time window
#------------------------------------------------------------------------------
def monitor_window(df, start, end, profiles,
                   prediction_profile, reference_prevalence):

    metadata = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "window_days": (end - start).days,
        "partial_window": (end - start).days < CONFIG["window_days"]
    }

    drift_rows = []

    for col, profile in profiles.items():

        result = assess_drift(df[col], profile)

        drift_rows.append({
            **metadata,
            "feature": col,
            "feature_type": profile["type"],
            "model_input": col in MODEL_FEATURES,
            **result
        })

    drift_df = pd.DataFrame(drift_rows)

    prediction_df = pd.DataFrame([{
        **metadata,
        "mean_prediction": df["purchase_probability"].mean(),
        "median_prediction": df["purchase_probability"].median(),
        "p95_prediction": df["purchase_probability"].quantile(0.95),
        **assess_drift(
            df["purchase_probability"],
            prediction_profile
        )
    }])

    quality_df = check_data_quality(df).assign(
        **metadata,
        period="test_replay"
    )

    # First snapshot: evaluate only outcomes mature at window close
    # Second snapshot: allow the remaining prediction horizons to finish
    performance_rows = []

    for name, as_of in [
        ("window_close", end),
        (
            "settled",
            end + pd.Timedelta(
                minutes=CONFIG["prediction_horizon_minutes"]
            )
        )
    ]:

        performance_rows.append({
            **metadata,
            "snapshot": name,
            **monitor_performance(
                df, as_of, reference_prevalence
            )
        })

    performance_df = pd.DataFrame(performance_rows)

    settled = performance_rows[-1]

    model_drift_alerts = int((
        drift_df["model_input"]
        & drift_df["status"].eq("alert")
    ).sum())

    model_drift_warnings = int((
        drift_df["model_input"]
        & drift_df["status"].eq("warning")
    ).sum())

    quality_alerts = int(
        quality_df["status"].eq("alert").sum()
    )

    review_reasons = []

    if model_drift_alerts:
        review_reasons.append("feature_drift")

    if prediction_df.iloc[0]["status"] == "alert":
        review_reasons.append("prediction_drift")

    if quality_alerts:
        review_reasons.append("data_quality")

    if settled["status"] == "review_required":
        review_reasons.append("performance_degradation")

    if review_reasons:

        review_status = "review_required"

    elif (
        model_drift_warnings
        or prediction_df.iloc[0]["status"] == "warning"
        or settled["status"] == "insufficient_data"
    ):

        review_status = "watch"

    else:
        review_status = "stable"

    summary = {
        **metadata,
        "n_sessions": len(df),
        "n_positives": settled["n_positives"],
        "feature_drift_alerts": model_drift_alerts,
        "feature_drift_warnings": model_drift_warnings,
        "prediction_psi": prediction_df.iloc[0]["psi"],
        "quality_alerts": quality_alerts,
        "average_precision": settled.get("average_precision"),
        "ap_lift": settled.get("ap_lift"),
        "roc_auc": settled.get("roc_auc"),
        "brier_score": settled.get("brier_score"),
        "brier_skill_score": settled.get("brier_skill_score"),
        "calibration_gap": settled.get("calibration_gap"),
        "review_status": review_status,
        "review_reasons": ", ".join(review_reasons)
    }

    return (
        drift_df, prediction_df, quality_df,
        performance_df, summary
    )


#------------------------------------------------------------------------------
# Replay held-out sessions through weekly monitoring windows
#------------------------------------------------------------------------------
def main():

    start_time = perf_counter()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    artifact, manifest = load_model_artifact()

    data_metadata = verify_data_files()

    data_hashes = {
        f["file"]: f["sha256"]
        for f in data_metadata["files"]
    }

    if data_hashes != manifest["data_sha256"]:
        raise ValueError("Development data changed after model selection")

    dev_df = load_development_data(
        splits=["train", "tune", "calibration"]
    )

    train_df = dev_df[dev_df["data_split"].eq("train")]
    cal_df = dev_df[dev_df["data_split"].eq("calibration")]

    reference_prevalence = (
        manifest["calibration_positives"]
        / manifest["calibration_rows"]
    )

    profiles, prediction_profile = build_reference_profiles(
        train_df, cal_df, artifact
    )

    reference_metadata = {
        "model_version": manifest["model_version"],
        "artifact_sha256": manifest["artifact_sha256"],
        "training_rows": len(train_df),
        "calibration_rows": len(cal_df),
        "reference_prevalence": reference_prevalence,
        "feature_profiles": profiles,
        "prediction_profile": prediction_profile,
        "monitoring_config": CONFIG
    }

    (OUTPUT_DIR / "reference_profiles.json").write_text(
        json.dumps(reference_metadata, indent=2)
    )

    test_df, _ = load_holdout(manifest)

    replay_df = load_replay_predictions(
        test_df, manifest
    )

    replay_df["replay_time"] = pd.to_datetime(
        replay_df["score_ts"], unit="us", utc=True
    )

    start = pd.Timestamp("2021-01-17", tz="UTC")
    end = pd.Timestamp("2021-02-01", tz="UTC")

    window_start = start

    drift_frames = []
    prediction_frames = []
    quality_frames = []
    performance_frames = []
    summary_rows = []

    # Check historical development data for known quality anomalies
    for split, df in dev_df.groupby("data_split"):

        quality_frames.append(
            check_data_quality(df).assign(
                period=split,
                window_start=None,
                window_end=None
            )
        )

    while window_start < end:

        window_end = min(
            window_start + pd.Timedelta(days=CONFIG["window_days"]),
            end
        )

        window_df = replay_df[
            replay_df["replay_time"].ge(window_start)
            & replay_df["replay_time"].lt(window_end)
        ].copy()

        if not window_df.empty:

            results = monitor_window(
                window_df,
                window_start,
                window_end,
                profiles,
                prediction_profile,
                reference_prevalence
            )

            drift, prediction, quality, performance, summary = results

            drift_frames.append(drift)
            prediction_frames.append(prediction)
            quality_frames.append(quality)
            performance_frames.append(performance)
            summary_rows.append(summary)

            print(
                f"{window_start.date()} to {window_end.date()} | "
                f"{len(window_df):,} sessions | "
                f"{summary['review_status']}"
            )

        window_start = window_end

    summary_df = pd.DataFrame(summary_rows)

    if summary_df["n_sessions"].sum() != len(replay_df):
        raise ValueError("Monitoring window reconciliation failed")

    outputs = {
        "feature_drift": pd.concat(drift_frames, ignore_index=True),
        "prediction_drift": pd.concat(prediction_frames, ignore_index=True),
        "data_quality_monitoring": pd.concat(quality_frames, ignore_index=True),
        "performance_monitoring": pd.concat(performance_frames, ignore_index=True),
        "monitoring_summary": summary_df
    }

    for name, df in outputs.items():

        df.to_csv(
            OUTPUT_DIR / f"{name}.csv", index=False
        )

    metadata = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "model_version": manifest["model_version"],
        "artifact_sha256": manifest["artifact_sha256"],
        "monitoring_type": "historical_replay",
        "feature_reference": "training",
        "prediction_reference": "calibration",
        "replayed_sessions": len(replay_df),
        "monitoring_windows": len(summary_df),
        "batch_offline_parity": True,
        "label_availability": "assumed_at_prediction_horizon_end",
        "model_retrained": False,
        "runtime_seconds": perf_counter() - start_time
    }

    (OUTPUT_DIR / "monitoring_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nMONITORING SUMMARY")

    print(summary_df[[
        "window_start", "n_sessions", "n_positives",
        "feature_drift_alerts", "prediction_psi",
        "average_precision", "brier_skill_score",
        "review_status"
    ]].round(4).to_string(index=False))

    print("\nHistorical monitoring complete.")
    print("No model retraining performed.")


if __name__ == "__main__":
    main()
