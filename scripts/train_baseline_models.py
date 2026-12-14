#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from src.feature_schema import TARGET_COL
from src.model_features import (
    MODEL_FEATURES, MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES, EXCLUDED_FEATURES
)
from src.model_data import load_development_data, get_xy
from src.modeling import build_model
from src.evaluation import (
    calculate_metrics,
    calculate_ranking_metrics
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs/tables"
MODEL_DIR = PROJECT_DIR / "models/baselines"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = json.loads(
    (PROJECT_DIR / "config/model_config.json").read_text()
)


#------------------------------------------------------------------------------
# Train baseline models using the training partition only
#------------------------------------------------------------------------------
def main():

    start = perf_counter()

    # Calibration and test data remain excluded
    df = load_development_data(
        splits=["train", "tune"]
    )

    train_df = df[df["data_split"].eq("train")].copy()
    tune_df = df[df["data_split"].eq("tune")].copy()

    X_train, y_train = get_xy(train_df)
    X_tune, y_tune = get_xy(tune_df)

    print("\n" + "-" * 78)
    print("MODEL TRAINING DATA")
    print("-" * 78)

    print("Training:", X_train.shape)
    print("Tuning:", X_tune.shape)
    print("Training positives:", y_train.sum())
    print("Tuning positives:", y_tune.sum())
    print("Selected features:", len(MODEL_FEATURES))

    metrics_rows = []
    ranking_frames = []
    runtime_rows = []

    #----------------------------------------------------------------------
    # Constant probability baseline
    #----------------------------------------------------------------------
    prevalence = float(y_train.mean())

    baseline_predictions = {
        "train": np.full(len(y_train), prevalence),
        "tune": np.full(len(y_tune), prevalence)
    }

    for split, y in [("train", y_train), ("tune", y_tune)]:

        predictions = baseline_predictions[split]

        metrics_rows.append(calculate_metrics(
            y, predictions, "prevalence_baseline", split
        ))

    #----------------------------------------------------------------------
    # Logistic regression and LightGBM candidates
    #----------------------------------------------------------------------
    candidates = [
        ("logistic_unweighted", "logistic_regression", None),
        ("logistic_balanced", "logistic_regression", "balanced"),
        ("lightgbm_unweighted", "lightgbm", None),
        ("lightgbm_balanced", "lightgbm", "balanced")
    ]

    for name, model_type, class_weight in candidates:

        print(f"\nTraining {name}...")

        fit_start = perf_counter()

        model = build_model(
            model_type=model_type,
            class_weight=class_weight
        )

        model.fit(X_train, y_train)

        fit_seconds = perf_counter() - fit_start

        runtime_rows.append({
            "model": name,
            "fit_seconds": fit_seconds
        })

        for split, X, y in [
            ("train", X_train, y_train),
            ("tune", X_tune, y_tune)
        ]:

            predictions = model.predict_proba(X)[:, 1]

            metrics_rows.append(calculate_metrics(
                y, predictions, name, split
            ))

            ranking_frames.append(calculate_ranking_metrics(
                y, predictions, name, split,
                top_fractions=CONFIG["ranking_top_fractions"],
                top_counts=CONFIG["ranking_top_counts"]
            ))

        joblib.dump(
            model,
            MODEL_DIR / f"{name}.joblib",
            compress=3
        )

        print(f"Fit time: {fit_seconds:.2f} seconds")

    #----------------------------------------------------------------------
    # Save model comparison and ranking results
    #----------------------------------------------------------------------
    metrics_df = pd.DataFrame(metrics_rows)
    ranking_df = pd.concat(ranking_frames, ignore_index=True)
    runtime_df = pd.DataFrame(runtime_rows)

    comparison = (
        metrics_df[metrics_df["split"].eq("tune")]
        .sort_values("average_precision", ascending=False)
        .reset_index(drop=True)
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "baseline_model_metrics.csv", index=False
    )

    ranking_df.to_csv(
        OUTPUT_DIR / "baseline_ranking_metrics.csv", index=False
    )

    runtime_df.to_csv(
        OUTPUT_DIR / "baseline_training_runtime.csv", index=False
    )

    comparison.to_csv(
        OUTPUT_DIR / "baseline_model_comparison.csv", index=False
    )

    # Record the selected feature schema
    feature_metadata = {
        "numeric_features": MODEL_NUMERIC_FEATURES,
        "categorical_features": MODEL_CATEGORICAL_FEATURES,
        "model_features": MODEL_FEATURES,
        "excluded_features": EXCLUDED_FEATURES
    }

    (MODEL_DIR / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, indent=2)
    )

    #----------------------------------------------------------------------
    # Display tuning results
    #----------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BASELINE MODEL COMPARISON — TUNING PARTITION")
    print("-" * 78)

    display_cols = [
        "model", "average_precision", "roc_auc",
        "brier_score", "log_loss", "mean_prediction"
    ]

    print(comparison[display_cols].round(6).to_string(index=False))

    print("\n" + "-" * 78)
    print("TOP-100 RANKING PERFORMANCE")
    print("-" * 78)

    top_100 = ranking_df[
        ranking_df["split"].eq("tune")
        & ranking_df["cutoff"].eq("top_100")
    ].sort_values("precision_at_k", ascending=False)

    print(top_100[[
        "model", "positives_captured",
        "precision_at_k", "recall_at_k", "lift_at_k"
    ]].round(4).to_string(index=False))

    print(f"\nTotal runtime: {perf_counter() - start:.2f} seconds")
    print("Calibration and test partitions not used.")
    print("Baseline probabilities have not been calibrated.")


if __name__ == "__main__":
    main()
