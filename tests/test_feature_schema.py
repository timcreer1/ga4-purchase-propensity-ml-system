#------------------------------------------------------------------------------
# Test the feature allowlist and extraction boundaries
#------------------------------------------------------------------------------
from src.feature_schema import (
    KEY_COLS, META_COLS, AUDIT_COLS, TARGET_COL,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    FEATURE_COLS, EXPORT_COLS, FORBIDDEN_FEATURES
)

from scripts.export_model_data import build_queries


#------------------------------------------------------------------------------
# Validate feature definitions
#------------------------------------------------------------------------------
def test_feature_counts():

    assert len(NUMERIC_FEATURES) == 41
    assert len(CATEGORICAL_FEATURES) == 7
    assert len(FEATURE_COLS) == 48
    assert len(EXPORT_COLS) == 58


def test_unique_feature_names():

    assert len(FEATURE_COLS) == len(set(FEATURE_COLS))
    assert len(EXPORT_COLS) == len(set(EXPORT_COLS))


def test_no_forbidden_model_features():

    assert not set(FEATURE_COLS) & FORBIDDEN_FEATURES


def test_feature_types_are_disjoint():

    assert not set(NUMERIC_FEATURES) & set(CATEGORICAL_FEATURES)


def test_identifiers_excluded_from_model():

    assert not set(KEY_COLS) & set(FEATURE_COLS)


def test_metadata_excluded_from_model():

    assert not set(META_COLS + AUDIT_COLS) & set(FEATURE_COLS)


def test_target_excluded_from_features():

    assert TARGET_COL not in FEATURE_COLS
    assert TARGET_COL not in EXPORT_COLS


#------------------------------------------------------------------------------
# Validate feature and label extraction queries
#------------------------------------------------------------------------------
def test_target_excluded_from_feature_query():

    queries = build_queries()

    assert TARGET_COL not in queries["development_features"]


def test_target_present_in_label_query():

    queries = build_queries()

    assert TARGET_COL in queries["development_labels"]


def test_holdout_excluded_from_extraction():

    for sql in build_queries().values():

        assert "'test'" not in sql.lower()

        for split in ["train", "tune", "calibration"]:
            assert f"'{split}'" in sql.lower()
