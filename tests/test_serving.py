#------------------------------------------------------------------------------
# Imports and synthetic model fixtures
#------------------------------------------------------------------------------
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.model_features import MODEL_FEATURES
from src.input_schema import SessionFeatures, MAX_BATCH_SIZE
from src.model_data import prepare_model_inputs
from src.modeling import build_model
from src.calibration import fit_sigmoid_calibrator
from src.inference import predict_probabilities
from src.serving import score_feature_frame

import api.main as api_main

PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample():

    return json.loads(
        (PROJECT_DIR / "data/samples/example_session.json").read_text()
    )


@pytest.fixture(scope="module")
def fitted_artifact():

    sample = json.loads(
        (PROJECT_DIR / "data/samples/example_session.json").read_text()
    )

    rng = np.random.default_rng(42)
    rows = []

    for i in range(300):

        row = sample.copy()

        row["elapsed_seconds_at_score"] = float(
            rng.uniform(0, 100)
        )

        row["ga_session_number"] = i % 5 + 1
        row["is_returning_customer"] = int(
            row["ga_session_number"] > 1
        )

        rows.append(row)

    df = pd.DataFrame(rows)

    X = prepare_model_inputs(df)

    y = (
        df["elapsed_seconds_at_score"] > 60
    ).astype(int).to_numpy()

    model = build_model(
        "lightgbm",
        params={
            "n_estimators": 10,
            "min_child_samples": 5,
            "n_jobs": 1
        }
    )

    model.fit(X.iloc[:200], y[:200])

    calibrator = fit_sigmoid_calibrator(
        model, X.iloc[200:250], y[200:250]
    )

    artifact = {
        "model_name": "synthetic_test_model",
        "model_version": "1.0.0",
        "base_model": model,
        "calibrated_model": calibrator,
        "feature_columns": MODEL_FEATURES,
        "target_column": "y_purchase_30m",
        "prediction_horizon_minutes": 30,
        "minimum_observed_events": 5
    }

    return artifact


@pytest.fixture
def client(monkeypatch, fitted_artifact):

    manifest = {
        "calibration_method": "sigmoid",
        "artifact_sha256": "synthetic_test_artifact"
    }

    monkeypatch.setattr(
        api_main, "load_model_artifact",
        lambda: (fitted_artifact, manifest)
    )

    with TestClient(api_main.app) as client:

        yield client


#------------------------------------------------------------------------------
# Input schema validation
#------------------------------------------------------------------------------
def test_schema_feature_order():

    assert list(SessionFeatures.model_fields) == MODEL_FEATURES


def test_valid_input(sample):

    result = SessionFeatures.model_validate(sample)

    assert len(result.model_dump()) == 36


@pytest.mark.parametrize("field,value", [
    ("n_events", 4),
    ("n_events", 5.5),
    ("n_events", "5"),
    ("elapsed_seconds_at_score", -1),
    ("elapsed_seconds_at_score", np.inf),
    ("score_hour", 24),
    ("score_day_of_week", 0),
    ("scoring_bucket_events", 6),
    ("n_distinct_items", 100),
    ("has_item_activity", 0),
    ("reached_view_item", 0),
    ("y_purchase_30m", 1),
    ("user_pseudo_id", "forbidden")
])
def test_invalid_input(sample, field, value):

    sample[field] = value

    with pytest.raises(ValidationError):
        SessionFeatures.model_validate(sample)


def test_missing_feature(sample):

    sample.pop("n_events")

    with pytest.raises(ValidationError):
        SessionFeatures.model_validate(sample)


def test_valid_timestamp_bucket(sample):

    sample["n_events"] = 6
    sample["scoring_bucket_events"] = 3
    sample["events_per_event_type"] = 1.5
    sample["engagement_time_per_event"] = 2000 / 6

    result = SessionFeatures.model_validate(sample)

    assert result.n_events == 6


#------------------------------------------------------------------------------
# Batch inference validation
#------------------------------------------------------------------------------
def test_batch_offline_parity(sample, fitted_artifact):

    df = pd.DataFrame([sample] * 3)

    batch = score_feature_frame(
        fitted_artifact, df, batch_size=2
    )

    offline = predict_probabilities(fitted_artifact, df)

    np.testing.assert_allclose(
        batch["purchase_probability"],
        offline["purchase_probability"],
        atol=1e-12,
        rtol=0
    )


def test_batch_target_rejected(sample, fitted_artifact):

    df = pd.DataFrame([sample])
    df["y_purchase_30m"] = 1

    with pytest.raises(ValueError, match="Outcome labels"):
        score_feature_frame(fitted_artifact, df)


def test_batch_preserves_index(sample, fitted_artifact):

    df = pd.DataFrame(
        [sample] * 3, index=[10, 20, 30]
    )

    result = score_feature_frame(
        fitted_artifact, df, batch_size=2
    )

    assert list(result.index) == [10, 20, 30]


#------------------------------------------------------------------------------
# API endpoint tests
#------------------------------------------------------------------------------
def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"]


def test_model_info_endpoint(client):

    response = client.get("/model-info")

    assert response.status_code == 200
    assert response.json()["n_features"] == 36


def test_predict_endpoint(client, sample):

    response = client.post("/predict", json=sample)

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["prediction"]["purchase_probability"] <= 1
    assert result["prediction_horizon_minutes"] == 30


def test_batch_endpoint(client, sample):

    response = client.post(
        "/predict-batch",
        json={"sessions": [sample, sample]}
    )

    assert response.status_code == 200
    assert response.json()["n_predictions"] == 2


def test_api_offline_parity(client, sample, fitted_artifact):

    response = client.post("/predict", json=sample)

    assert response.status_code == 200

    offline = predict_probabilities(
        fitted_artifact, pd.DataFrame([sample])
    ).iloc[0]["purchase_probability"]

    api_probability = response.json()[
        "prediction"
    ]["purchase_probability"]

    assert api_probability == pytest.approx(
        offline, abs=1e-12, rel=0
    )


def test_api_single_batch_parity(client, sample):

    single = client.post("/predict", json=sample)

    batch = client.post(
        "/predict-batch",
        json={"sessions": [sample, sample]}
    )

    assert single.status_code == batch.status_code == 200

    single_prob = single.json()[
        "prediction"
    ]["purchase_probability"]

    batch_prob = batch.json()[
        "predictions"
    ][0]["purchase_probability"]

    assert single_prob == pytest.approx(
        batch_prob, abs=1e-12, rel=0
    )


def test_unseen_category(client, sample):

    sample["channel_source"] = "previously_unseen_source"

    response = client.post("/predict", json=sample)

    assert response.status_code == 200


def test_invalid_request(client, sample):

    sample["n_events"] = 2

    response = client.post("/predict", json=sample)

    assert response.status_code == 422


def test_empty_batch_rejected(client):

    response = client.post(
        "/predict-batch", json={"sessions": []}
    )

    assert response.status_code == 422


def test_oversized_batch_rejected(client, sample):

    response = client.post(
        "/predict-batch",
        json={"sessions": [sample] * (MAX_BATCH_SIZE + 1)}
    )

    assert response.status_code == 422
