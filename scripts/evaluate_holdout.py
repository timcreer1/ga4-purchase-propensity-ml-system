#------------------------------------------------------------------------------
# Imports and configuration
#------------------------------------------------------------------------------
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import hashlib
import json

import db_dtypes
import joblib
import numpy as np
import pandas as pd

from src.feature_schema import KEY_COLS, TARGET_COL
from src.model_data import (
    prepare_model_inputs, verify_data_files
)
from src.inference import load_model_artifact, predict_probabilities
from src.evaluation import calculate_metrics, calculate_ranking_metrics
from src.calibration import calibration_table
from src.explainability import explain_predictions, summarise_shap
from scripts.export_holdout_data import validate_holdout

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data/processed"
OUTPUT_DIR = PROJECT_DIR / "outputs/tables"

CONFIG = json.loads(
    (PROJECT_DIR / "config/evaluation_config.json").read_text()
)


#------------------------------------------------------------------------------
# Validate and load the held-out dataset
#------------------------------------------------------------------------------
def load_holdout(manifest):

    metadata = json.loads(
        (DATA_DIR / "holdout_metadata.json").read_text()
    )

    if metadata["artifact_sha256"] != manifest["artifact_sha256"]:
        raise ValueError("Holdout and model versions do not match")

    config_hash = hashlib.sha256(
        (PROJECT_DIR / "config/evaluation_config.json").read_bytes()
    ).hexdigest()

    if config_hash != metadata["evaluation_config_sha256"]:
        raise ValueError("Evaluation configuration changed after export")

    for file in metadata["files"]:

        path = DATA_DIR / file["file"]

        checksum = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if checksum != file["sha256"]:
            raise ValueError(f"Holdout checksum mismatch: {path.name}")

    features = pd.read_parquet(DATA_DIR / "test_features.parquet")
    labels = pd.read_parquet(DATA_DIR / "test_labels.parquet")

    df = validate_holdout(features, labels)

    return df.sort_values(
        ["score_ts"] + KEY_COLS
    ).reset_index(drop=True), metadata


#------------------------------------------------------------------------------
# Evaluate performance across customer segments
#------------------------------------------------------------------------------
def evaluate_subgroups(df):

    rows = []

    for col in CONFIG["subgroup_columns"]:

        for value, subset in df.groupby(col, dropna=False):

            n = len(subset)
            positives = int(subset[TARGET_COL].sum())

            row = {
                "segment_type": col,
                "segment": str(value),
                "n_sessions": n,
                "n_positives": positives,
                "prevalence": positives / n
            }

            if (
                n >= CONFIG["minimum_subgroup_sessions"]
                and positives >= CONFIG["minimum_subgroup_positives"]
                and positives < n
            ):

                metrics = calculate_metrics(
                    subset[TARGET_COL],
                    subset["purchase_probability"],
                    "calibrated_model", "test"
                )

                row.update({
                    "average_precision": metrics["average_precision"],
                    "roc_auc": metrics["roc_auc"],
                    "brier_score": metrics["brier_score"],
                    "mean_prediction": metrics["mean_prediction"],
                    "sufficient_sample": True
                })

            else:
                row["sufficient_sample"] = False

            rows.append(row)

    return pd.DataFrame(rows)


#------------------------------------------------------------------------------
# Analyse prediction errors at fixed review capacity
#------------------------------------------------------------------------------
def evaluate_review_errors(df, top_n=100):

    ranked = df.sort_values(
        "purchase_probability",
        ascending=False,
        kind="stable"
    ).copy()

    ranked["review_selected"] = 0
    ranked.iloc[:top_n, ranked.columns.get_loc("review_selected")] = 1

    ranked["review_outcome"] = np.select(
        [
            ranked["review_selected"].eq(1) & ranked[TARGET_COL].eq(1),
            ranked["review_selected"].eq(1) & ranked[TARGET_COL].eq(0),
            ranked["review_selected"].eq(0) & ranked[TARGET_COL].eq(1)
        ],
        [
            "captured_purchase",
            "reviewed_non_purchase",
            "missed_purchase"
        ],
        default="unselected_non_purchase"
    )

    error_summary = (
        ranked.groupby("review_outcome")
        .agg(
            n_sessions=(TARGET_COL, "size"),
            mean_probability=("purchase_probability", "mean"),
            mean_elapsed_seconds=("elapsed_seconds_at_score", "mean"),
            product_view_rate=("reached_view_item", "mean"),
            cart_reach_rate=("reached_add_to_cart", "mean"),
            item_activity_rate=("has_item_activity", "mean")
        )
        .reset_index()
    )

    return ranked, error_summary


#------------------------------------------------------------------------------
# Evaluate the frozen model without refitting
#------------------------------------------------------------------------------
def main():

    start = perf_counter()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    artifact, manifest = load_model_artifact()

    dev_metadata = verify_data_files()

    dev_checksums = {
        f["file"]: f["sha256"] for f in dev_metadata["files"]
    }

    if dev_checksums != manifest["data_sha256"]:
        raise ValueError("Development dataset has changed")

    test_df, holdout_metadata = load_holdout(manifest)

    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    predictions = predict_probabilities(artifact, test_df)

    test_df = pd.concat([test_df, predictions], axis=1)

    #----------------------------------------------------------------------
    # Compare against frozen baseline models
    #----------------------------------------------------------------------
    baseline_path = (
        PROJECT_DIR / "models/baselines/logistic_unweighted.joblib"
    )

    baseline_hash = hashlib.sha256(
        baseline_path.read_bytes()
    ).hexdigest()

    if baseline_hash != holdout_metadata["baseline_sha256"]:
        raise ValueError("Baseline model changed after holdout export")

    logistic = joblib.load(baseline_path)

    X_test = prepare_model_inputs(
        test_df, artifact["feature_columns"]
    )

    train_prevalence = (
        dev_metadata["expected_positives"]["train"]
        / dev_metadata["expected_rows"]["train"]
    )

    cal_prevalence = (
        manifest["calibration_positives"]
        / manifest["calibration_rows"]
    )

    model_predictions = {
        "training_prevalence": np.full(len(test_df), train_prevalence),
        "calibration_prevalence": np.full(len(test_df), cal_prevalence),
        "logistic_unweighted": logistic.predict_proba(X_test)[:, 1],
        "lightgbm_uncalibrated": test_df["raw_probability"].to_numpy(),
        "lightgbm_calibrated": test_df["purchase_probability"].to_numpy()
    }

    metrics_rows, ranking_frames, reliability_frames = [], [], []

    for name, probabilities in model_predictions.items():

        metrics_rows.append(
            calculate_metrics(y_test, probabilities, name, "test")
        )

        ranking_frames.append(
            calculate_ranking_metrics(
                y_test, probabilities, name, "test",
                top_fractions=CONFIG["ranking_top_fractions"],
                top_counts=CONFIG["ranking_top_counts"]
            )
        )

        if name in ["lightgbm_uncalibrated", "lightgbm_calibrated"]:

            reliability_frames.append(
                calibration_table(y_test, probabilities, name)
            )

    metrics_df = pd.DataFrame(metrics_rows)

    ranking_df = pd.concat(ranking_frames, ignore_index=True)
    reliability_df = pd.concat(reliability_frames, ignore_index=True)

    #----------------------------------------------------------------------
    # Returning versus unseen users
    #----------------------------------------------------------------------
    dev_users = pd.read_parquet(
        DATA_DIR / "development_features.parquet",
        columns=["user_pseudo_id"]
    )

    test_df["user_seen_in_development"] = np.where(
        test_df["user_pseudo_id"].isin(dev_users["user_pseudo_id"]),
        "seen", "unseen"
    )

    subgroup_df = evaluate_subgroups(test_df)

    #----------------------------------------------------------------------
    # Analyse errors at a fixed top-100 review capacity
    #----------------------------------------------------------------------
    ranked_df, error_df = evaluate_review_errors(test_df, top_n=100)

    #----------------------------------------------------------------------
    # Explain a fixed random sample of held-out predictions
    #----------------------------------------------------------------------
    shap_sample = test_df.sample(
        n=min(CONFIG["shap_sample_size"], len(test_df)),
        random_state=CONFIG["random_state"]
    )

    shap_values, base_values = explain_predictions(
        artifact, shap_sample
    )

    shap_importance, shap_groups = summarise_shap(shap_values)

    #----------------------------------------------------------------------
    # Save evaluation outputs
    #----------------------------------------------------------------------
    outputs = {
        "test_model_metrics": metrics_df,
        "test_ranking_metrics": ranking_df,
        "test_calibration_reliability": reliability_df,
        "test_subgroup_metrics": subgroup_df,
        "test_error_analysis": error_df,
        "shap_feature_importance": shap_importance,
        "shap_group_importance": shap_groups
    }

    for name, df in outputs.items():

        df.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    prediction_cols = KEY_COLS + [
        "score_ts", "score_time", "score_date",
        TARGET_COL, "raw_probability", "purchase_probability",
        "user_seen_in_development", "review_selected",
        "review_outcome"
    ]

    ranked_df[prediction_cols].to_parquet(
        DATA_DIR / "test_predictions.parquet",
        index=False,
        compression="snappy"
    )

    evaluation_metadata = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": manifest["model_version"],
        "artifact_sha256": manifest["artifact_sha256"],
        "test_rows": len(test_df),
        "test_positives": int(y_test.sum()),
        "test_prevalence": float(y_test.mean()),
        "shap_sample_size": len(shap_sample),
        "shap_output_scale": "uncalibrated_log_odds",
        "review_capacity": 100,
        "model_refitted": False,
        "runtime_seconds": perf_counter() - start
    }

    (OUTPUT_DIR / "evaluation_metadata.json").write_text(
        json.dumps(evaluation_metadata, indent=2)
    )

    print("\n" + "-" * 78)
    print("FINAL HOLDOUT PERFORMANCE")
    print("-" * 78)

    print(metrics_df.round(6).to_string(index=False))

    print("\nCalibrated ranking performance:")

    print(
        ranking_df[
            ranking_df["model"].eq("lightgbm_calibrated")
        ].round(4).to_string(index=False)
    )

    print("\nTop 10 SHAP features:")
    print(shap_importance.head(10).round(4).to_string(index=False))

    print("\nReview outcome summary:")
    print(error_df.round(4).to_string(index=False))

    print(f"\nTotal runtime: {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
