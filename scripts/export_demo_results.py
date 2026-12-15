#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import hashlib
import json

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs"
ASSET_DIR = PROJECT_DIR / "assets/results"
MODEL_DIR = PROJECT_DIR / "models/selected"


#------------------------------------------------------------------------------
# Export approved aggregate evaluation and monitoring results
#------------------------------------------------------------------------------
def main():

    manifest = json.loads(
        (MODEL_DIR / "model_manifest.json").read_text()
    )

    evaluation = json.loads(
        (OUTPUT_DIR / "tables/evaluation_metadata.json").read_text()
    )

    monitoring = json.loads(
        (OUTPUT_DIR / "monitoring/monitoring_metadata.json").read_text()
    )

    for metadata in [evaluation, monitoring]:

        if metadata["artifact_sha256"] != manifest["artifact_sha256"]:
            raise ValueError("Results do not match the released model")

    files = {
        "tables": [
            "test_model_metrics.csv",
            "test_ranking_metrics.csv",
            "test_calibration_reliability.csv",
            "shap_feature_importance.csv",
            "shap_group_importance.csv",
            "feature_group_ablation.csv",
            "api_latency_benchmark.csv"
        ],
        "monitoring": [
            "monitoring_summary.csv",
            "feature_drift.csv",
            "prediction_drift.csv",
            "data_quality_monitoring.csv",
            "performance_monitoring.csv"
        ]
    }

    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    exported = []

    for folder, filenames in files.items():

        for filename in filenames:

            source = OUTPUT_DIR / folder / filename
            df = pd.read_csv(source)

            forbidden = {
                "user_pseudo_id", "user_id",
                "ga_session_id", "score_ts",
                "score_time", "y_purchase_30m"
            }

            if forbidden.intersection(df.columns):
                raise ValueError(
                    f"Session-level information detected: {filename}"
                )

            destination = ASSET_DIR / filename
            df.to_csv(destination, index=False)

            exported.append({
                "file": filename,
                "rows": len(df),
                "sha256": hashlib.sha256(
                    destination.read_bytes()
                ).hexdigest()
            })

    metadata = {
        "model_version": manifest["model_version"],
        "artifact_sha256": manifest["artifact_sha256"],
        "selected_model": manifest["selected_model"],
        "test_rows": evaluation["test_rows"],
        "test_positives": evaluation["test_positives"],
        "test_prevalence": evaluation["test_prevalence"],
        "monitoring_windows": monitoring["monitoring_windows"],
        "monitoring_type": monitoring["monitoring_type"],
        "shap_output_scale": evaluation["shap_output_scale"],
        "files": exported
    }

    (ASSET_DIR / "results_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print(pd.DataFrame(exported)[["file", "rows"]].to_string(index=False))
    print("\nAggregate demonstration results exported.")


if __name__ == "__main__":
    main()
