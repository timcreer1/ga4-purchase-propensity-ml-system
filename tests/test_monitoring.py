#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest

from src.monitoring import (
    population_stability_index,
    build_numeric_profile,
    build_categorical_profile,
    get_distribution,
    assess_drift,
    check_data_quality,
    mature_label_mask,
    monitor_performance
)


#------------------------------------------------------------------------------
# PSI and numerical drift tests
#------------------------------------------------------------------------------
def test_identical_distributions():

    assert population_stability_index(
        [20, 30, 50], [20, 30, 50]
    ) == pytest.approx(0)


def test_shifted_distributions():

    psi = population_stability_index(
        [90, 10], [10, 90]
    )

    assert psi > 0.25


def test_zero_counts():

    psi = population_stability_index(
        [100, 0], [0, 100]
    )

    assert np.isfinite(psi)


def test_numeric_distribution_reconciliation():

    reference = pd.Series([0, 1, 2, 3, np.nan])
    current = pd.Series([-10, 0, 1, 100, np.nan])

    profile = build_numeric_profile(reference)

    counts, missing_rate, _ = get_distribution(
        current, profile
    )

    assert counts.sum() == len(current)
    assert counts[0] == 1
    assert counts[-2] == 1
    assert counts[-1] == 1
    assert missing_rate == pytest.approx(0.2)


def test_constant_feature_drift():

    profile = build_numeric_profile(
        pd.Series([0] * 100)
    )

    result = assess_drift(
        pd.Series([1] * 100), profile
    )

    assert result["status"] == "alert"


#------------------------------------------------------------------------------
# Categorical drift tests
#------------------------------------------------------------------------------
def test_unseen_categories():

    profile = build_categorical_profile(
        pd.Series(["a", "b"] * 50)
    )

    result = assess_drift(
        pd.Series(["a", "new_category"] * 50),
        profile
    )

    assert result["unseen_category_rate"] == pytest.approx(0.5)
    assert "unseen_categories" in result["reasons"]


def test_missing_category_handling():

    reference = pd.Series([
        "a", "b", None, "(not set)"
    ])

    profile = build_categorical_profile(reference)

    counts, missing_rate, _ = get_distribution(
        reference, profile
    )

    assert counts.sum() == 4
    assert missing_rate == pytest.approx(0.5)


#------------------------------------------------------------------------------
# Delayed outcome availability tests
#------------------------------------------------------------------------------
def test_label_maturity_boundary():

    timestamps = pd.Series([
        pd.Timestamp("2021-01-17 10:00:00", tz="UTC").value // 1000,
        pd.Timestamp("2021-01-17 10:01:00", tz="UTC").value // 1000
    ])

    result = mature_label_mask(
        timestamps,
        pd.Timestamp("2021-01-17 10:30:00", tz="UTC")
    )

    assert result.tolist() == [True, False]


def test_timezone_required():

    with pytest.raises(ValueError, match="timezone-aware"):

        mature_label_mask(
            pd.Series([1000000]),
            pd.Timestamp("2021-01-17")
        )


def test_pending_labels_do_not_change_metrics():

    early = pd.Timestamp(
        "2021-01-17 10:00:00", tz="UTC"
    ).value // 1000

    late = pd.Timestamp(
        "2021-01-17 10:50:00", tz="UTC"
    ).value // 1000

    y = (np.arange(1200) % 20 == 0).astype(int)

    df = pd.DataFrame({
        "score_ts": [early] * 1100 + [late] * 100,
        "y_purchase_30m": y,
        "purchase_probability": np.where(y == 1, 0.2, 0.02)
    })

    as_of = pd.Timestamp(
        "2021-01-17 11:00:00", tz="UTC"
    )

    original = monitor_performance(df, as_of, 0.05)

    mutated = df.copy()

    mutated.loc[1100:, "y_purchase_30m"] = (
        1 - mutated.loc[1100:, "y_purchase_30m"]
    )

    updated = monitor_performance(
        mutated, as_of, 0.05
    )

    assert original == updated
    assert original["pending_labels"] == 100
    assert original["status"] == "provisional"


def test_insufficient_performance_data():

    df = pd.DataFrame({
        "score_ts": [1000000] * 10,
        "y_purchase_30m": [0] * 10,
        "purchase_probability": [0.01] * 10
    })

    result = monitor_performance(
        df,
        pd.Timestamp("2021-01-17", tz="UTC"),
        0.01
    )

    assert result["status"] == "insufficient_data"


#------------------------------------------------------------------------------
# Data quality regression test
#------------------------------------------------------------------------------
def test_extreme_item_quantity_detected():

    df = pd.DataFrame({
        "n_events": [5, 5],
        "n_distinct_event_names": [4, 4],
        "elapsed_seconds_at_score": [10, 10],
        "scoring_bucket_events": [1, 1],
        "score_ts": [10000000, 10000000],
        "feature_max_event_ts": [10000000, 10000000],
        "item_max_event_ts": [10000000, 10000000],
        "observed_purchase_events": [0, 0],
        "engagement_time_msec_sum": [100, 100],
        "avg_item_price": [20.0, 20.0],
        "max_item_price": [20.0, 20.0],
        "item_quantity_sum": [1, 10000012]
    })

    result = check_data_quality(df)

    quantity = result[
        result["check"].eq("extreme_item_quantity")
    ].iloc[0]

    assert quantity["violations"] == 1
    assert quantity["status"] == "alert"
    assert result["violations"].sum() == 1

def test_arrow_categorical_distribution():

    reference = pd.Series(
        ["a", "a", "b", None],
        dtype="string[pyarrow]"
    )

    current = pd.Series(
        ["a", "b", "new", None, "(not set)"],
        dtype="string[pyarrow]"
    )

    profile = build_categorical_profile(
        reference, min_frequency=2
    )

    counts, missing_rate, unseen_rate = get_distribution(
        current, profile
    )

    assert counts.tolist() == [1, 1, 1, 2]
    assert missing_rate == pytest.approx(0.4)
    assert unseen_rate == pytest.approx(0.2)