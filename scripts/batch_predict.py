#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone
import argparse
import hashlib
import json

import db_dtypes
import pandas as pd

from src.feature_schema import KEY_COLS
from src.inference import load_model_artifact
from src.serving import score_feature_frame

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs/predictions"


#------------------------------------------------------------------------------
# Load an inference dataset
#------------------------------------------------------------------------------
def read_input(path):

    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    raise ValueError("Input must be CSV or Parquet")


#------------------------------------------------------------------------------
# Execute batch inference
#------------------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)

    parser.add_argument(
        "--output", type=Path,
        default=OUTPUT_DIR / "batch_predictions.parquet"
    )

    parser.add_argument("--batch-size", type=int, default=1000)

    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output paths must differ")

    if args.output.suffix.lower() not in [".parquet", ".csv"]:
        raise ValueError("Output must be CSV or Parquet")

    start = perf_counter()

    artifact, manifest = load_model_artifact()

    df = read_input(args.input)

    print("Model:", artifact["model_name"])
    print("Input sessions:", len(df))

    #--------------------------------------------------------------------------
    # Generate calibrated probabilities
    #--------------------------------------------------------------------------
    predictions = score_feature_frame(
        artifact, df, batch_size=args.batch_size
    )

    metadata_cols = [
        col for col in KEY_COLS + ["score_ts", "score_time"]
        if col in df.columns
    ]

    result = pd.concat([
        df[metadata_cols],
        predictions
    ], axis=1)

    result["model_version"] = artifact["model_version"]

    #--------------------------------------------------------------------------
    # Save predictions and execution metadata
    #--------------------------------------------------------------------------
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.suffix.lower() == ".parquet":

        result.to_parquet(
            args.output, index=False, compression="snappy"
        )

    else:
        result.to_csv(args.output, index=False)

    elapsed = perf_counter() - start

    metadata = {
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
        "artifact_sha256": manifest["artifact_sha256"],
        "input_file": args.input.name,
        "input_sha256": hashlib.sha256(
            args.input.read_bytes()
        ).hexdigest(),
        "output_file": args.output.name,
        "output_sha256": hashlib.sha256(
            args.output.read_bytes()
        ).hexdigest(),
        "rows_scored": len(result),
        "batch_size": args.batch_size,
        "runtime_seconds": elapsed,
        "sessions_per_second": len(result) / elapsed,
        "mean_purchase_probability": float(
            result["purchase_probability"].mean()
        )
    }

    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print("\nBatch inference complete")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
