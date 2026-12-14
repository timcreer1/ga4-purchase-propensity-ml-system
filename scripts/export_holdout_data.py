#------------------------------------------------------------------------------
# Imports and configuration
#------------------------------------------------------------------------------
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

import pandas as pd
from google.cloud import bigquery

from src.feature_schema import KEY_COLS, EXPORT_COLS, TARGET_COL
from src.model_data import verify_data_files
from src.inference import load_model_artifact

from scripts.export_model_data import (
    BQ_PROJECT, BQ_LOCATION, FEATURE_TABLE, COHORT_TABLE,
    estimate_query, execute_query
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "data/processed"

CONFIG = json.loads(
    (PROJECT_DIR / "config/evaluation_config.json").read_text()
)


#------------------------------------------------------------------------------
# Construct holdout-only extraction queries
#------------------------------------------------------------------------------
def build_holdout_queries():

    columns = ", ".join(EXPORT_COLS)

    return {
        "test_features": f"""
            SELECT {columns}
            FROM `{FEATURE_TABLE}`
            WHERE data_split = 'test'
        """,
        "test_labels": f"""
            SELECT user_pseudo_id, ga_session_id,
                   data_split, {TARGET_COL}
            FROM `{COHORT_TABLE}`
            WHERE data_split = 'test'
        """
    }


#------------------------------------------------------------------------------
# Validate holdout features and labels
#------------------------------------------------------------------------------
def validate_holdout(features, labels):

    expected_rows = CONFIG["expected_test_rows"]

    for name, df in [("features", features), ("labels", labels)]:

        if len(df) != expected_rows:
            raise ValueError(f"{name}: unexpected holdout size")

        if df[KEY_COLS].isna().any().any():
            raise ValueError(f"{name}: missing session keys")

        if df.duplicated(KEY_COLS).any():
            raise ValueError(f"{name}: duplicate session keys")

        if not df["data_split"].eq("test").all():
            raise ValueError(f"{name}: unexpected data partition")

    if list(features.columns) != EXPORT_COLS:
        raise ValueError("Unexpected holdout feature schema")

    if TARGET_COL in features.columns:
        raise ValueError("Target detected in feature dataset")

    if not labels[TARGET_COL].isin([0, 1]).all():
        raise ValueError("Invalid target values")

    merged = features.merge(
        labels,
        on=KEY_COLS + ["data_split"],
        how="inner",
        validate="one_to_one"
    )

    if len(merged) != expected_rows:
        raise ValueError("Holdout key reconciliation failed")

    if not features["feature_max_event_ts"].eq(
        features["score_ts"]
    ).all():
        raise ValueError("Invalid feature timestamp")

    if (features["item_max_event_ts"].notna()
        & features["item_max_event_ts"].gt(features["score_ts"])).any():
        raise ValueError("Future item information detected")

    if not features["observed_purchase_events"].eq(0).all():
        raise ValueError("Observed purchase events detected")

    score_time = pd.to_datetime(
        features["score_ts"], unit="us", utc=True
    )

    start = pd.Timestamp("2021-01-17", tz="UTC")
    end = pd.Timestamp("2021-02-01", tz="UTC")

    if not (
        score_time.ge(start)
        & (score_time + pd.Timedelta(minutes=30)).lt(end)
    ).all():
        raise ValueError("Holdout temporal boundary violation")

    return merged


#------------------------------------------------------------------------------
# Export the frozen holdout dataset
#------------------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-gib", type=float, default=1.0)
    args = parser.parse_args()

    if args.max_gib <= 0:
        raise ValueError("--max-gib must be positive")

    max_bytes = int(args.max_gib * 1024**3)

    _, manifest = load_model_artifact()

    if manifest["model_version"] != CONFIG["model_version"]:
        raise ValueError("Unexpected model version")

    dev_metadata = verify_data_files()

    dev_checksums = {
        f["file"]: f["sha256"]
        for f in dev_metadata["files"]
    }

    if dev_checksums != manifest["data_sha256"]:
        raise ValueError("Development dataset has changed")

    baseline_path = (
        PROJECT_DIR / "models/baselines/logistic_unweighted.joblib"
    )

    baseline_hash = hashlib.sha256(
        baseline_path.read_bytes()
    ).hexdigest()

    client = bigquery.Client(
        project=BQ_PROJECT,
        location=BQ_LOCATION
    )

    queries = build_holdout_queries()

    for name, sql in queries.items():

        estimate = estimate_query(client, sql)

        print(f"{name}: {estimate / 1024**2:.2f} MiB")

        if estimate > max_bytes:
            raise ValueError("Query exceeds configured limit")

    if not args.execute:
        print("Dry run complete. Holdout not downloaded.")
        return

    metadata_path = OUTPUT_DIR / "holdout_metadata.json"

    if metadata_path.exists():
        raise FileExistsError("Holdout has already been exported")

    datasets = {}
    jobs = {}

    for name, sql in queries.items():

        datasets[name], jobs[name] = execute_query(
            client, sql, max_bytes
        )

    validate_holdout(
        datasets["test_features"],
        datasets["test_labels"]
    )

    files = []

    for name, df in datasets.items():

        path = OUTPUT_DIR / f"{name}.parquet"

        df.to_parquet(path, index=False, compression="snappy")

        files.append({
            "file": path.name,
            "rows": len(df),
            "columns": df.shape[1],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        })

    metadata = {
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "model_version": manifest["model_version"],
        "artifact_sha256": manifest["artifact_sha256"],
        "baseline_sha256": baseline_hash,
        "evaluation_config_sha256": hashlib.sha256(
            (PROJECT_DIR / "config/evaluation_config.json").read_bytes()
        ).hexdigest(),
        "files": files,
        "jobs": jobs
    }

    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(pd.DataFrame(files).to_string(index=False))
    print("\nHoldout extraction and validation complete.")


if __name__ == "__main__":
    main()
