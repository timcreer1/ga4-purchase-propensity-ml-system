#------------------------------------------------------------------------------
# Imports and sample paths
#------------------------------------------------------------------------------
from pathlib import Path
import json

import pytest

from fastapi.testclient import TestClient

from src.inference import load_model_artifact
from api.main import app

PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_DIR / "data/samples"


@pytest.fixture
def sample():

    return json.loads(
        (SAMPLE_DIR / "example_session.json").read_text()
    )


@pytest.fixture
def reference():

    return json.loads(
        (SAMPLE_DIR / "expected_prediction.json").read_text()
    )


#------------------------------------------------------------------------------
# Validate the actual distributed model
#------------------------------------------------------------------------------
def test_release_model_integrity(reference):

    artifact, manifest = load_model_artifact()

    assert artifact["model_version"] == reference["model_version"]
    assert manifest["artifact_sha256"] == reference["artifact_sha256"]
    assert len(artifact["feature_columns"]) == 36


def test_release_prediction_parity(sample, reference):

    with TestClient(app) as client:

        response = client.post("/predict", json=sample)

        assert response.status_code == 200

        result = response.json()

        assert result["model_version"] == reference["model_version"]

        for key, expected in reference["prediction"].items():

            assert result["prediction"][key] == pytest.approx(
                expected, rel=1e-7, abs=1e-9
            )


def test_release_batch_prediction_parity(sample, reference):

    with TestClient(app) as client:

        response = client.post(
            "/predict-batch",
            json={"sessions": [sample, sample]}
        )

        assert response.status_code == 200
        assert response.json()["n_predictions"] == 2

        for prediction in response.json()["predictions"]:

            for key, expected in reference["prediction"].items():

                assert prediction[key] == pytest.approx(
                    expected, rel=1e-7, abs=1e-9
                )
