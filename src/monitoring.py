#------------------------------------------------------------------------------
# Imports and configuration
#------------------------------------------------------------------------------
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.feature_schema import TARGET_COL
from src.evaluation import calculate_metrics, calculate_ranking_metrics

PROJECT_DIR = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (PROJECT_DIR / "config/monitoring_config.json").read_text()
)


#------------------------------------------------------------------------------
# Population Stability Index
#------------------------------------------------------------------------------
def population_stability_index(reference_counts, current_counts,
                               epsilon=CONFIG["psi_epsilon"]):

    ref = np.asarray(reference_counts, dtype=float)
    cur = np.asarray(current_counts, dtype=float)

    if ref.shape != cur.shape:
        raise ValueError("Distribution dimensions do not match")

    if (ref < 0).any() or (cur < 0).any():
        raise ValueError("Negative distribution counts")

    if ref.sum() == 0 or cur.sum() == 0:
        raise ValueError("Empty distribution")

    ref = np.maximum(ref / ref.sum(), epsilon)
    cur = np.maximum(cur / cur.sum(), epsilon)

    ref /= ref.sum()
    cur /= cur.sum()

    return float(np.sum((cur - ref) * np.log(cur / ref)))


#------------------------------------------------------------------------------
# Build fixed numerical reference bins
#------------------------------------------------------------------------------
def _numeric_values(series):

    return pd.to_numeric(
        series, errors="raise"
    ).to_numpy(dtype=float, na_value=np.nan)


def build_numeric_profile(series, n_bins=CONFIG["numeric_bins"]):

    values = _numeric_values(series)
    valid = values[np.isfinite(values)]

    if len(valid):

        edges = np.unique(
            np.quantile(valid, np.linspace(0, 1, n_bins + 1))
        ).tolist()

    else:
        edges = []

    profile = {
        "type": "numeric",
        "edges": edges
    }

    counts, missing_rate, _ = get_distribution(series, profile)

    profile["reference_counts"] = counts.tolist()
    profile["reference_missing_rate"] = missing_rate

    return profile


#------------------------------------------------------------------------------
# Build categorical reference distributions
#------------------------------------------------------------------------------
def _category_values(series):

    s = series.astype("string").str.strip()

    return s.mask(s.isin(["", "(not set)"]))


def build_categorical_profile(
    series,
    min_frequency=CONFIG["categorical_min_frequency"]
):

    s = _category_values(series)
    counts = s.value_counts()

    profile = {
        "type": "categorical",
        "known_categories": sorted(counts.index.tolist()),
        "common_categories": sorted(
            counts[counts >= min_frequency].index.tolist()
        )
    }

    counts, missing_rate, _ = get_distribution(series, profile)

    profile["reference_counts"] = counts.tolist()
    profile["reference_missing_rate"] = missing_rate

    return profile


#------------------------------------------------------------------------------
# Apply fixed reference bins to incoming observations
#------------------------------------------------------------------------------
def get_distribution(series, profile):

    if len(series) == 0:
        raise ValueError("Empty monitoring window")

    if profile["type"] == "numeric":

        values = _numeric_values(series)
        edges = np.asarray(profile["edges"], dtype=float)

        missing = ~np.isfinite(values)
        valid = values[~missing]

        if len(edges):

            # Preserve dedicated bins for out-of-range and missing values
            codes = np.searchsorted(edges, valid, side="left") + 1
            codes[valid < edges[0]] = 0

            counts = np.bincount(
                codes, minlength=len(edges) + 3
            )

            counts[-1] = missing.sum()

        else:

            counts = np.array([
                len(valid), missing.sum()
            ], dtype=int)

        unseen_rate = 0.0

    elif profile["type"] == "categorical":

        s = _category_values(series)

        common = profile["common_categories"]
        known = set(profile["known_categories"])

        mapping = {
            value: i for i, value in enumerate(common)
        }

        rare_code = len(common)
        unseen_code = rare_code + 1
        missing_code = rare_code + 2

        missing = s.isna()
        unseen = s.notna() & ~s.isin(known)

        codes = (
    s.map(mapping)
    .fillna(rare_code)
    .to_numpy(dtype=np.int64, copy=True))

        codes[unseen.to_numpy(dtype=bool)] = unseen_code
        codes[missing.to_numpy(dtype=bool)] = missing_code

        counts = np.bincount(
            codes,
            minlength=missing_code + 1)

        unseen_rate = float(unseen.mean())

    else:
        raise ValueError("Unknown reference profile type")

    if counts.sum() != len(series):
        raise ValueError("Distribution counts do not reconcile")

    return counts, float(missing.mean()), unseen_rate


#------------------------------------------------------------------------------
# Feature drift assessment
#------------------------------------------------------------------------------
def assess_drift(series, profile):

    counts, missing_rate, unseen_rate = get_distribution(
        series, profile
    )

    psi = population_stability_index(
        profile["reference_counts"], counts
    )

    missing_change = (
        missing_rate - profile["reference_missing_rate"]
    )

    reasons = []

    if psi >= CONFIG["psi_alert_threshold"]:
        reasons.append("high_psi")

    elif psi >= CONFIG["psi_warning_threshold"]:
        reasons.append("moderate_psi")

    if abs(missing_change) >= CONFIG["missing_rate_change_threshold"]:
        reasons.append("missingness_change")

    if unseen_rate >= CONFIG["unseen_category_threshold"]:
        reasons.append("unseen_categories")

    if "high_psi" in reasons:
        status = "alert"

    elif reasons:
        status = "warning"

    else:
        status = "stable"

    return {
        "n_sessions": len(series),
        "psi": psi,
        "reference_missing_rate": profile["reference_missing_rate"],
        "current_missing_rate": missing_rate,
        "missing_rate_change": missing_change,
        "unseen_category_rate": unseen_rate,
        "status": status,
        "reasons": ", ".join(reasons)
    }


#------------------------------------------------------------------------------
# Data quality monitoring
#------------------------------------------------------------------------------
def check_data_quality(df):

    quantity = _numeric_values(df["item_quantity_sum"])

    required_cols = [
        "n_events", "n_distinct_event_names",
        "elapsed_seconds_at_score", "scoring_bucket_events",
        "score_ts", "feature_max_event_ts",
        "observed_purchase_events"
    ]

    missing_required = df[required_cols].isna().any(axis=1)

    invalid_landmark = (
        df["n_events"].lt(5)
        | df["scoring_bucket_events"].lt(1)
        | df["scoring_bucket_events"].gt(df["n_events"])
        | (
            df["n_events"] - df["scoring_bucket_events"]
        ).ge(5)
    )

    checks = {
        "missing_required_features": int(missing_required.sum()),
        "invalid_scoring_landmark": int(invalid_landmark.sum()),
        "invalid_event_boundary": int(
            df["feature_max_event_ts"].ne(df["score_ts"]).sum()
        ),
        "future_item_events": int(
            df["item_max_event_ts"].gt(df["score_ts"]).sum()
        ),
        "observed_purchase_events": int(
            df["observed_purchase_events"].ne(0).sum()
        ),
        "negative_elapsed_time": int(
            df["elapsed_seconds_at_score"].lt(0).sum()
        ),
        "negative_engagement": int(
            df["engagement_time_msec_sum"].lt(0).sum()
        ),
        "negative_item_prices": int(
            (
                df["avg_item_price"].lt(0)
                | df["max_item_price"].lt(0)
            ).sum()
        ),
        "invalid_item_quantity": int(
            ((quantity < 0) | ~np.isfinite(quantity)).sum()
        ),
        "extreme_item_quantity": int(
            (quantity > CONFIG["maximum_item_quantity"]).sum()
        )
    }

    return pd.DataFrame([
        {
            "check": name,
            "n_sessions": len(df),
            "violations": count,
            "violation_rate": count / len(df),
            "status": "alert" if count else "pass"
        }
        for name, count in checks.items()
    ])


#------------------------------------------------------------------------------
# Determine when future outcome labels become observable
#------------------------------------------------------------------------------
def mature_label_mask(score_ts, as_of,
                      horizon_minutes=CONFIG["prediction_horizon_minutes"]):

    score_time = pd.to_datetime(
        score_ts, unit="us", utc=True
    )

    as_of = pd.Timestamp(as_of)

    if as_of.tzinfo is None:
        raise ValueError("Monitoring timestamp must be timezone-aware")

    horizon_end = score_time + pd.Timedelta(minutes=horizon_minutes)

    return horizon_end.le(as_of)


#------------------------------------------------------------------------------
# Evaluate model performance using mature outcomes only
#------------------------------------------------------------------------------
def monitor_performance(df, as_of, reference_prevalence):

    mature = mature_label_mask(df["score_ts"], as_of)

    observed = df.loc[mature].copy()

    n = len(observed)
    pending = len(df) - n

    if not observed[TARGET_COL].isin([0, 1]).all():
        raise ValueError("Invalid mature outcomes")

    positives = int(observed[TARGET_COL].sum())

    result = {
        "as_of": pd.Timestamp(as_of).isoformat(),
        "total_sessions": len(df),
        "mature_labels": n,
        "pending_labels": pending,
        "label_coverage": n / len(df),
        "n_positives": positives
    }

    if (
        n < CONFIG["minimum_performance_sessions"]
        or positives < CONFIG["minimum_performance_positives"]
        or positives == n
    ):

        result["status"] = "insufficient_data"
        result["reasons"] = "Insufficient mature observations or outcomes"

        return result

    y = observed[TARGET_COL].to_numpy(dtype=int)
    p = observed["purchase_probability"].to_numpy(dtype=float)

    metrics = calculate_metrics(
        y, p, "frozen_model", "replay"
    )

    ranking = calculate_ranking_metrics(
        y, p, "frozen_model", "replay",
        top_fractions=(CONFIG["review_fraction"],),
        top_counts=()
    ).iloc[0]

    # Use calibration prevalence as a fixed reference forecast
    baseline_brier = np.mean(
        (y - reference_prevalence) ** 2
    )

    brier_skill = 1 - metrics["brier_score"] / baseline_brier

    ap_lift = (
        metrics["average_precision"] / metrics["prevalence"]
    )

    calibration_gap = (
        metrics["mean_prediction"] - metrics["prevalence"]
    )

    reasons = []

    if ap_lift < CONFIG["minimum_ap_lift"]:
        reasons.append("low_ranking_skill")

    if brier_skill < 0:
        reasons.append("negative_brier_skill")

    if abs(calibration_gap) >= CONFIG["maximum_calibration_gap"]:
        reasons.append("calibration_gap")

    status = "review_required" if reasons else "stable"

    if pending:
        status = "provisional"

    result.update({
        "prevalence": metrics["prevalence"],
        "mean_prediction": metrics["mean_prediction"],
        "average_precision": metrics["average_precision"],
        "roc_auc": metrics["roc_auc"],
        "brier_score": metrics["brier_score"],
        "log_loss": metrics["log_loss"],
        "ap_lift": ap_lift,
        "reference_brier_score": baseline_brier,
        "brier_skill_score": brier_skill,
        "calibration_gap": calibration_gap,
        "precision_at_5pct": ranking["precision_at_k"],
        "recall_at_5pct": ranking["recall_at_k"],
        "lift_at_5pct": ranking["lift_at_k"],
        "status": status,
        "reasons": ", ".join(reasons)
    })

    return result
