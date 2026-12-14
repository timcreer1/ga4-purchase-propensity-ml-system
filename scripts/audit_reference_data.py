#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import json

import pandas as pd
import pyarrow.parquet as pq

PROJECT_DIR = Path(__file__).resolve().parents[1]
REFERENCE_DIR = PROJECT_DIR / "data/reference"
OUTPUT_DIR = PROJECT_DIR / "outputs/tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "sessions",
    "funnel_features",
    "items_session",
    "session_label"
]

KEY_COLS = ["user_pseudo_id", "ga_session_id"]
TARGET_COL = "y_purchase"


#------------------------------------------------------------------------------
# Load original GA4 tables and inspect their structure
#------------------------------------------------------------------------------
def audit_reference_data():

    tables = {}
    summary = []
    schema_rows = []

    for name in FILES:

        path = REFERENCE_DIR / f"{name}.parquet"

        if not path.exists():
            raise FileNotFoundError(f"Missing reference file: {path.name}")

        df = pd.read_parquet(path)
        metadata = pq.ParquetFile(path).metadata
        tables[name] = df

        missing_keys = [col for col in KEY_COLS if col not in df.columns]

        if missing_keys:
            raise ValueError(f"{name}: missing key columns {missing_keys}")

        summary.append({
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "unique_sessions": len(df[KEY_COLS].drop_duplicates()),
            "duplicate_session_keys": int(df.duplicated(KEY_COLS).sum()),
            "null_session_keys": int(df[KEY_COLS].isna().any(axis=1).sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_values": int(df.isna().sum().sum()),
            "row_groups": metadata.num_row_groups,
            "file_size_mb": round(path.stat().st_size / 1024**2, 2)
        })

        for col in df.columns:
            schema_rows.append({
                "table": name,
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_n": int(df[col].isna().sum()),
                "missing_pct": round(df[col].isna().mean() * 100, 4),
                "unique_values": int(df[col].nunique())
            })

    summary_df = pd.DataFrame(summary)
    schema_df = pd.DataFrame(schema_rows)

    print("\n" + "-" * 78)
    print("REFERENCE DATA SUMMARY")
    print("-" * 78)
    print(summary_df.to_string(index=False))

    summary_df.to_csv(OUTPUT_DIR / "reference_data_summary.csv", index=False)
    schema_df.to_csv(OUTPUT_DIR / "reference_data_schema.csv", index=False)

    return tables, summary_df, schema_df


#------------------------------------------------------------------------------
# Check consistency of session identifiers across the four tables
#------------------------------------------------------------------------------
def check_session_keys(tables):

    base_keys = pd.MultiIndex.from_frame(
        tables["sessions"][KEY_COLS].dropna().drop_duplicates()
    )

    results = []

    for name, df in tables.items():

        keys = pd.MultiIndex.from_frame(
            df[KEY_COLS].dropna().drop_duplicates()
        )

        results.append({
            "table": name,
            "matched_sessions": len(base_keys.intersection(keys)),
            "missing_from_table": len(base_keys.difference(keys)),
            "additional_sessions": len(keys.difference(base_keys))
        })

    result_df = pd.DataFrame(results)

    print("\n" + "-" * 78)
    print("SESSION KEY RECONCILIATION")
    print("-" * 78)
    print(result_df.to_string(index=False))

    result_df.to_csv(OUTPUT_DIR / "reference_key_checks.csv", index=False)

    return result_df


#------------------------------------------------------------------------------
# Inspect date coverage and original purchase labels
#------------------------------------------------------------------------------
def check_dates_and_labels(tables):

    sessions = tables["sessions"]
    labels = tables["session_label"]

    if TARGET_COL not in labels.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")

    y = labels[TARGET_COL]

    metadata = {
        "total_sessions": len(sessions),
        "total_users": int(sessions["user_pseudo_id"].nunique()),
        "label_rows": len(labels),
        "missing_labels": int(y.isna().sum()),
        "invalid_labels": int((y.notna() & ~y.isin([0, 1])).sum()),
        "purchasing_sessions": int(y.eq(1).sum()),
        "non_purchasing_sessions": int(y.eq(0).sum()),
        "purchase_rate": float(y.eq(1).mean()),
        "date_ranges": {}
    }

    for col in ["session_date", "session_start_time", "session_end_time",
                "week_start_date"]:

        if col in sessions.columns:

            dates = pd.to_datetime(sessions[col], errors="coerce", utc=True)

            metadata["date_ranges"][col] = {
                "min": str(dates.min()),
                "max": str(dates.max()),
                "missing_or_invalid": int(dates.isna().sum())
            }

    print("\n" + "-" * 78)
    print("DATE COVERAGE AND PURCHASE LABELS")
    print("-" * 78)
    print(json.dumps(metadata, indent=2))

    output_path = OUTPUT_DIR / "reference_data_metadata.json"
    output_path.write_text(json.dumps(metadata, indent=2))

    return metadata


#------------------------------------------------------------------------------
# Run the reference data audit
#------------------------------------------------------------------------------
if __name__ == "__main__":

    tables, summary_df, schema_df = audit_reference_data()

    key_checks = check_session_keys(tables)
    metadata = check_dates_and_labels(tables)

    print("\nReference data audit complete.")
    print("Outputs saved to outputs/tables/")

