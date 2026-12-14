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

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "data/processed"

CONFIG = json.loads(
    (PROJECT_DIR / "config/data_config.json").read_text()
)

BQ_PROJECT = CONFIG["source_table"].split(".")[0]
BQ_DATASET = CONFIG["bq_dataset"]
BQ_LOCATION = CONFIG["bq_location"]

FEATURE_TABLE = f"{BQ_PROJECT}.{BQ_DATASET}.session_features"
COHORT_TABLE = f"{BQ_PROJECT}.{BQ_DATASET}.session_cohort"

DEV_SPLITS = ["train", "tune", "calibration"]

EXPECTED_ROWS = {
    "train": 127428,
    "tune": 36412,
    "calibration": 21402
}

EXPECTED_POSITIVES = {
    "train": 2946,
    "tune": 254,
    "calibration": 192
}


#------------------------------------------------------------------------------
# Construct development-only extraction queries
#------------------------------------------------------------------------------
def build_queries():

    columns = ",\n    ".join(EXPORT_COLS)
    splits = ", ".join(f"'{s}'" for s in DEV_SPLITS)

    return {
        "development_features": f"""
            SELECT {columns}
            FROM `{FEATURE_TABLE}`
            WHERE data_split IN ({splits})
        """,
        "development_labels": f"""
            SELECT user_pseudo_id, ga_session_id,
                   data_split, {TARGET_COL}
            FROM `{COHORT_TABLE}`
            WHERE data_split IN ({splits})
        """
    }


#------------------------------------------------------------------------------
# Estimate processing volume without executing the query
#------------------------------------------------------------------------------
def estimate_query(client, sql):

    config = bigquery.QueryJobConfig(
        dry_run=True, use_query_cache=False
    )

    job = client.query(sql, job_config=config)

    return int(job.total_bytes_processed)


#------------------------------------------------------------------------------
# Execute query with a processing limit
#------------------------------------------------------------------------------
def execute_query(client, sql, max_bytes):

    config = bigquery.QueryJobConfig(
        maximum_bytes_billed=max_bytes
    )

    job = client.query(sql, job_config=config)

    df = job.result().to_dataframe(
        create_bqstorage_client=False
    )

    metadata = {
        "job_id": job.job_id,
        "bytes_processed": job.total_bytes_processed,
        "bytes_billed": job.total_bytes_billed
    }

    return df, metadata


#------------------------------------------------------------------------------
# Validate schemas, session keys and temporal partitions
#------------------------------------------------------------------------------
def validate_exports(features, labels):

    for name, df in [("features", features), ("labels", labels)]:

        if df[KEY_COLS].isna().any().any():
            raise ValueError(f"{name}: missing session identifiers")

        if df.duplicated(KEY_COLS).any():
            raise ValueError(f"{name}: duplicate session identifiers")

        counts = df["data_split"].value_counts().to_dict()

        if counts != EXPECTED_ROWS:
            raise ValueError(f"{name}: unexpected split counts {counts}")

    if list(features.columns) != EXPORT_COLS:
        raise ValueError("Unexpected feature schema")

    if TARGET_COL in features.columns:
        raise ValueError("Target found in feature dataset")

    if not labels[TARGET_COL].isin([0, 1]).all():
        raise ValueError("Invalid target values")

    merged = features[KEY_COLS + ["data_split"]].merge(
        labels, on=KEY_COLS, how="outer",
        validate="one_to_one",
        suffixes=("_feature", "_label"),
        indicator=True
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError("Feature and label keys do not match")

    if not merged["data_split_feature"].eq(
        merged["data_split_label"]
    ).all():
        raise ValueError("Partition mismatch")

    positives = (
        labels.groupby("data_split")[TARGET_COL]
        .sum().astype(int).to_dict()
    )

    if positives != EXPECTED_POSITIVES:
        raise ValueError(f"Unexpected positive counts: {positives}")

    if not features["feature_max_event_ts"].eq(
        features["score_ts"]
    ).all():
        raise ValueError("Invalid feature observation boundary")

    item_ts = features["item_max_event_ts"]

    if (item_ts.notna() & item_ts.gt(features["score_ts"])).any():
        raise ValueError("Future item events detected")

    if not features["observed_purchase_events"].eq(0).all():
        raise ValueError("Purchase events detected before scoring")

    print("\nAll export validation checks passed.")


#------------------------------------------------------------------------------
# Save compressed Parquet and record checksums
#------------------------------------------------------------------------------
def save_parquet(df, name):

    path = OUTPUT_DIR / f"{name}.parquet"

    df.to_parquet(path, index=False, compression="snappy")

    return {
        "file": path.name,
        "rows": len(df),
        "columns": df.shape[1],
        "size_mb": round(path.stat().st_size / 1024**2, 3),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    }


#------------------------------------------------------------------------------
# Execute the extraction workflow
#------------------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-gib", type=float, default=1.0)
    args = parser.parse_args()

    if args.max_gib <= 0:
        raise ValueError("--max-gib must be positive")

    max_bytes = int(args.max_gib * 1024**3)

    client = bigquery.Client(
        project=BQ_PROJECT, location=BQ_LOCATION
    )

    queries = build_queries()
    estimates = {}

    print("\n" + "-" * 78)
    print("BIGQUERY EXTRACTION ESTIMATES")
    print("-" * 78)

    for name, sql in queries.items():

        estimate = estimate_query(client, sql)
        estimates[name] = estimate

        print(f"{name}: {estimate / 1024**2:,.2f} MiB")

        if estimate > max_bytes:
            raise ValueError(f"{name} exceeds configured limit")

    if not args.execute:
        print("\nDry run complete. No data downloaded.")
        print("Use --execute to run the extraction.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {}
    jobs = {}

    for name, sql in queries.items():

        print(f"\nExtracting {name}...")

        df, job_metadata = execute_query(client, sql, max_bytes)

        datasets[name] = df
        jobs[name] = job_metadata

        print(f"Downloaded {len(df):,} rows")

    validate_exports(
        datasets["development_features"],
        datasets["development_labels"]
    )

    files = [
        save_parquet(df, name)
        for name, df in datasets.items()
    ]

    metadata = {
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "source_tables": [FEATURE_TABLE, COHORT_TABLE],
        "development_splits": DEV_SPLITS,
        "test_data_exported": False,
        "expected_rows": EXPECTED_ROWS,
        "expected_positives": EXPECTED_POSITIVES,
        "estimated_bytes": estimates,
        "jobs": jobs,
        "files": files
    }

    (OUTPUT_DIR / "extraction_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\n" + "-" * 78)
    print("EXTRACTION COMPLETE")
    print("-" * 78)

    print(pd.DataFrame(files).to_string(index=False))


if __name__ == "__main__":
    main()
