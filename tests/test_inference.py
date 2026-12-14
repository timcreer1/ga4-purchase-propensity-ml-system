#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest

from src.model_features import (
    MODEL_FEATURES, MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES
)

from src.modeling import build_model
from src.model_data import prepare_model_inputs
from src.calibration import fit_sigmoid_calibrator
from src.inference import predict_probabilities
from src.explainability import explain_predictions, summarise_shap
from scripts.export_holdout_data import build_holdout_queries


#------------------------------------------------------------------------------
# Synthetic fitted inference artifact
#------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def inference_fixture():

    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        col: rng.integers(0, 10, size=600)
        for col in MODEL_NUMERIC_FEATURES
    })

    for col in MODEL_CATEGORICAL_FEATURES:
        df[col] = rng.choice(["category_a", "category_b"], size=600)

    y = (
        df["n_events"] + df["n_product_views"] > 10
    ).astype(int).to_numpy()

    X = prepare_model_inputs(df)

    model = build_model(
        "lightgbm",
        params={
            "n_estimators": 20,
            "min_child_samples": 5,
            "n_jobs": 1
        }
    )

    model.fit(X.iloc[:400], y[:400])

    calibrator = fit_sigmoid_calibrator(
        model, X.iloc[400:500], y[400:500]
    )

    artifact = {
        "base_model": model,
        "calibrated_model": calibrator,
        "feature_columns": MODEL_FEATURES
    }

    return artifact, df.iloc[500:].copy()


#------------------------------------------------------------------------------
# Inference checks
#------------------------------------------------------------------------------
def test_prediction_dimensions(inference_fixture):

    artifact, df = inference_fixture

    result = predict_probabilities(artifact, df)

    assert result.shape == (100, 2)
    assert np.isfinite(result.to_numpy()).all()


def test_probability_bounds(inference_fixture):

    artifact, df = inference_fixture

    result = predict_probabilities(artifact, df)

    assert result.ge(0).all().all()
    assert result.le(1).all().all()


def test_single_batch_prediction_parity(inference_fixture):

    artifact, df = inference_fixture

    batch = predict_probabilities(artifact, df)

    single = predict_probabilities(artifact, df.iloc[:1])

    np.testing.assert_allclose(
        batch.iloc[0].to_numpy(),
        single.iloc[0].to_numpy(),
        atol=1e-12, rtol=0
    )


def test_unseen_category_prediction(inference_fixture):

    artifact, df = inference_fixture

    sample = df.iloc[:1].copy()
    sample["channel_source"] = "new_acquisition_source"

    result = predict_probabilities(artifact, sample)

    assert np.isfinite(result.to_numpy()).all()


def test_empty_prediction_rejected(inference_fixture):

    artifact, df = inference_fixture

    with pytest.raises(ValueError, match="No observations"):
        predict_probabilities(artifact, df.iloc[:0])


#------------------------------------------------------------------------------
# Explainability checks
#------------------------------------------------------------------------------
def test_shap_feature_dimensions(inference_fixture):

    artifact, df = inference_fixture

    values, base = explain_predictions(artifact, df.iloc[:10])

    assert values.shape == (10, len(MODEL_FEATURES))
    assert list(values.columns) == MODEL_FEATURES
    assert len(base) == 10


def test_shap_additivity(inference_fixture):

    artifact, df = inference_fixture

    X = prepare_model_inputs(df.iloc[:10])

    model = artifact["base_model"]

    transformed = model.named_steps["preprocessor"].transform(X)

    raw_margin = model.named_steps["classifier"].predict(
        transformed, raw_score=True
    )

    values, base = explain_predictions(artifact, df.iloc[:10])

    np.testing.assert_allclose(
        base + values.sum(axis=1),
        raw_margin,
        atol=1e-6
    )


def test_shap_summary(inference_fixture):

    artifact, df = inference_fixture

    values, _ = explain_predictions(artifact, df.iloc[:10])

    features, groups = summarise_shap(values)

    assert len(features) == len(MODEL_FEATURES)
    assert features["mean_abs_shap"].ge(0).all()
    assert groups["mean_abs_group_shap"].ge(0).all()


#------------------------------------------------------------------------------
# Holdout extraction boundaries
#------------------------------------------------------------------------------
def test_holdout_queries():

    queries = build_holdout_queries()

    for sql in queries.values():

        assert "'test'" in sql
        assert "'train'" not in sql
        assert "'tune'" not in sql
        assert "'calibration'" not in sql


def test_holdout_target_separation():

    queries = build_holdout_queries()

    assert "y_purchase_30m" not in queries["test_features"]
    assert "y_purchase_30m" in queries["test_labels"]
