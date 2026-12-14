#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest

from src.feature_schema import FORBIDDEN_FEATURES
from src.model_features import (
    MODEL_FEATURES, MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES, EXCLUDED_FEATURES
)
from src.model_data import (
    prepare_model_inputs, load_development_data
)
from src.modeling import build_model
from src.evaluation import (
    calculate_metrics, calculate_ranking_metrics
)


#------------------------------------------------------------------------------
# Synthetic model inputs
#------------------------------------------------------------------------------
@pytest.fixture
def sample_features():

    rng = np.random.default_rng(42)
    n = 100

    df = pd.DataFrame({
        col: rng.integers(0, 10, size=n)
        for col in MODEL_NUMERIC_FEATURES
    })

    for col in MODEL_CATEGORICAL_FEATURES:
        df[col] = ["category_a", "category_b"] * (n // 2)

    df.loc[0, "avg_item_price"] = np.nan
    df.loc[1, "channel_source"] = None

    return df


#------------------------------------------------------------------------------
# Feature selection and input validation
#------------------------------------------------------------------------------
def test_selected_feature_counts():

    assert len(MODEL_FEATURES) == 36
    assert len(MODEL_NUMERIC_FEATURES) == 29
    assert len(MODEL_CATEGORICAL_FEATURES) == 7


def test_excluded_features():

    assert not set(MODEL_FEATURES) & set(EXCLUDED_FEATURES)


def test_forbidden_features():

    assert not set(MODEL_FEATURES) & FORBIDDEN_FEATURES


def test_quantity_feature_excluded():

    assert "item_quantity_sum" not in MODEL_FEATURES


def test_missing_required_feature(sample_features):

    df = sample_features.drop(columns=["n_events"])

    with pytest.raises(ValueError, match="Missing required"):
        prepare_model_inputs(df)


def test_infinite_numeric_feature(sample_features):

    sample_features["avg_item_price"] = np.inf

    with pytest.raises(ValueError, match="Infinite"):
        prepare_model_inputs(sample_features)


def test_holdout_rejected():

    with pytest.raises(ValueError, match="Invalid development"):
        load_development_data(splits=["test"])


def test_feature_order(sample_features):

    X = prepare_model_inputs(sample_features)

    assert list(X.columns) == MODEL_FEATURES


#------------------------------------------------------------------------------
# Model fitting and unseen category handling
#------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model_type",
    ["logistic_regression", "lightgbm"]
)
def test_model_fit_and_prediction(model_type, sample_features):

    X = prepare_model_inputs(sample_features)
    y = np.array([0, 0, 0, 0, 1] * 20)

    params = None

    if model_type == "lightgbm":

        params = {
            "n_estimators": 5,
            "min_child_samples": 2,
            "n_jobs": 1
        }

    model = build_model(model_type, params=params)
    model.fit(X, y)

    predictions = model.predict_proba(X)[:, 1]

    assert predictions.shape == (100,)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()

    # Introduce a category absent from training
    X_new = X.iloc[:2].copy()
    X_new["channel_source"] = "unseen_source"

    predictions_new = model.predict_proba(X_new)[:, 1]

    assert np.isfinite(predictions_new).all()


#------------------------------------------------------------------------------
# Model evaluation checks
#------------------------------------------------------------------------------
def test_perfect_prediction_metrics():

    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    result = calculate_metrics(
        y, probabilities, "test_model", "tune"
    )

    assert result["average_precision"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)


def test_ranking_metrics():

    y = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.9, 0.2, 0.8])

    result = calculate_ranking_metrics(
        y, probabilities, "test_model", "tune",
        top_fractions=(0.5,),
        top_counts=()
    ).iloc[0]

    assert result["precision_at_k"] == pytest.approx(1.0)
    assert result["recall_at_k"] == pytest.approx(1.0)
    assert result["lift_at_k"] == pytest.approx(2.0)


def test_constant_predictions():

    result = calculate_ranking_metrics(
        [0, 1, 0, 1],
        [0.5, 0.5, 0.5, 0.5],
        "baseline", "tune"
    )

    assert result["precision_at_k"].isna().all()
