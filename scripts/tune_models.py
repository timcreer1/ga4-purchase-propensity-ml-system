#------------------------------------------------------------------------------
# Imports and configuration
#------------------------------------------------------------------------------
from pathlib import Path
from time import perf_counter
import hashlib
import json

import joblib
import pandas as pd

from src.model_features import MODEL_FEATURES, MODEL_FEATURE_GROUPS
from src.model_data import load_development_data, get_xy, verify_data_files
from src.modeling import build_model
from src.evaluation import calculate_metrics, calculate_ranking_metrics

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs/tables"
MODEL_DIR = PROJECT_DIR / "models/selected"

CONFIG = json.loads(
    (PROJECT_DIR / "config/tuning_config.json").read_text()
)


#------------------------------------------------------------------------------
# Build baseline and regularised model candidates
#------------------------------------------------------------------------------
def build_candidates():

    candidates = []

    for model_type in ["logistic_regression", "lightgbm"]:

        prefix = "logistic" if model_type == "logistic_regression" else "lightgbm"

        for weight in CONFIG["class_weights"]:

            suffix = "unweighted" if weight is None else weight

            candidates.append({
                "name": f"{prefix}_{suffix}",
                "model_type": model_type,
                "class_weight": weight,
                "params": {}
            })

    for candidate in CONFIG["lightgbm_candidates"]:

        for weight in CONFIG["class_weights"]:

            suffix = "unweighted" if weight is None else weight

            candidates.append({
                "name": f"lightgbm_{candidate['name']}_{suffix}",
                "model_type": "lightgbm",
                "class_weight": weight,
                "params": candidate["params"]
            })

    return candidates


#------------------------------------------------------------------------------
# Fit and evaluate one candidate
#------------------------------------------------------------------------------
def fit_candidate(candidate, X_train, y_train, feature_cols=None):

    model = build_model(
        model_type=candidate["model_type"],
        class_weight=candidate["class_weight"],
        feature_cols=feature_cols,
        params=candidate["params"]
    )

    model.fit(X_train, y_train)

    return model


def select_best_candidate(results):

    valid = results.dropna(subset=["average_precision"])

    if valid.empty:
        raise ValueError("No valid tuning results")

    return valid.sort_values(
        ["average_precision", "model"],
        ascending=[False, True]
    ).iloc[0]


#------------------------------------------------------------------------------
# Run feature-group ablations using the selected model configuration
#------------------------------------------------------------------------------
def run_ablation(candidate, train_df, tune_df, full_ap):

    rows = [{
        "excluded_group": "none",
        "n_features": len(MODEL_FEATURES),
        "average_precision": full_ap,
        "ap_change": 0.0
    }]

    for group, group_features in MODEL_FEATURE_GROUPS.items():

        feature_cols = [
            col for col in MODEL_FEATURES
            if col not in group_features
        ]

        X_train, y_train = get_xy(train_df, feature_cols)
        X_tune, y_tune = get_xy(tune_df, feature_cols)

        model = fit_candidate(
            candidate, X_train, y_train, feature_cols
        )

        predictions = model.predict_proba(X_tune)[:, 1]

        metrics = calculate_metrics(
            y_tune, predictions, candidate["name"], "tune"
        )

        ap = metrics["average_precision"]

        rows.append({
            "excluded_group": group,
            "n_features": len(feature_cols),
            "average_precision": ap,
            "ap_change": ap - full_ap,
            "roc_auc": metrics["roc_auc"],
            "brier_score": metrics["brier_score"]
        })

        print(f"Excluded {group}: AP = {ap:.6f}")

    return pd.DataFrame(rows)


#------------------------------------------------------------------------------
# Train candidates and select using tuning average precision only
#------------------------------------------------------------------------------
def main():

    start = perf_counter()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_development_data(splits=["train", "tune"])

    train_df = df[df["data_split"].eq("train")].copy()
    tune_df = df[df["data_split"].eq("tune")].copy()

    X_train, y_train = get_xy(train_df)
    X_tune, y_tune = get_xy(tune_df)

    candidates = build_candidates()

    metrics_rows = []
    ranking_frames = []
    fitted_models = {}

    print(f"\nModel candidates: {len(candidates)}")
    print("Training:", X_train.shape)
    print("Tuning:", X_tune.shape)

    for candidate in candidates:

        name = candidate["name"]
        fit_start = perf_counter()

        model = fit_candidate(candidate, X_train, y_train)
        fitted_models[name] = model

        fit_seconds = perf_counter() - fit_start

        for split, X, y in [
            ("train", X_train, y_train),
            ("tune", X_tune, y_tune)
        ]:

            predictions = model.predict_proba(X)[:, 1]

            metrics = calculate_metrics(
                y, predictions, name, split
            )

            metrics.update({
                "model_type": candidate["model_type"],
                "class_weight": str(candidate["class_weight"]),
                "fit_seconds": fit_seconds
            })

            metrics_rows.append(metrics)

            if split == "tune":

                ranking_frames.append(
                    calculate_ranking_metrics(
                        y, predictions, name, split
                    )
                )

                print(
                    f"{name:<42} "
                    f"AP={metrics['average_precision']:.6f}"
                )

    metrics_df = pd.DataFrame(metrics_rows)
    ranking_df = pd.concat(ranking_frames, ignore_index=True)

    tune_results = (
        metrics_df[metrics_df["split"].eq("tune")]
        .sort_values("average_precision", ascending=False)
        .reset_index(drop=True)
    )

    selected = select_best_candidate(tune_results)
    selected_name = selected["model"]

    candidate = next(
        c for c in candidates if c["name"] == selected_name
    )

    print("\n" + "-" * 78)
    print("SELECTED MODEL:", selected_name)
    print("-" * 78)

    # Ablations are diagnostic and do not change the selected model
    ablation_df = run_ablation(
        candidate, train_df, tune_df,
        float(selected["average_precision"])
    )

    #----------------------------------------------------------------------
    # Save results and freeze the selected model
    #----------------------------------------------------------------------
    metrics_df.to_csv(
        OUTPUT_DIR / "tuning_model_metrics.csv", index=False
    )

    tune_results.to_csv(
        OUTPUT_DIR / "tuning_model_comparison.csv", index=False
    )

    ranking_df.to_csv(
        OUTPUT_DIR / "tuning_ranking_metrics.csv", index=False
    )

    ablation_df.to_csv(
        OUTPUT_DIR / "feature_group_ablation.csv", index=False
    )

    model_path = MODEL_DIR / "selected_model.joblib"

    joblib.dump(
        fitted_models[selected_name],
        model_path,
        compress=3
    )

    data_metadata = verify_data_files()

    manifest = {
        "selected_model": selected_name,
        "model_type": candidate["model_type"],
        "class_weight": candidate["class_weight"],
        "parameter_overrides": candidate["params"],
        "feature_columns": MODEL_FEATURES,
        "selection_metric": "average_precision",
        "tuning_average_precision": float(selected["average_precision"]),
        "training_rows": len(X_train),
        "tuning_rows": len(X_tune),
        "training_split": "train",
        "selection_split": "tune",
        "calibration_used": False,
        "test_used": False,
        "ablation_used_for_selection": False,
        "data_sha256": {
            f["file"]: f["sha256"]
            for f in data_metadata["files"]
        },
        "model_sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()
    }

    (MODEL_DIR / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n" + "-" * 78)
    print("TUNING RESULTS")
    print("-" * 78)

    print(tune_results[[
        "model", "average_precision",
        "roc_auc", "brier_score", "log_loss"
    ]].round(6).to_string(index=False))

    print("\nFeature ablation results:")
    print(ablation_df.round(6).to_string(index=False))

    print(f"\nTotal runtime: {perf_counter() - start:.2f} seconds")
    print("Selected model frozen.")
    print("Calibration and test partitions not used.")


if __name__ == "__main__":
    main()
