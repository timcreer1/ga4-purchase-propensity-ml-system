#------------------------------------------------------------------------------
# Imports and sample paths
#------------------------------------------------------------------------------
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from time import sleep, monotonic
import argparse
import json
import math

PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_DIR / "data/samples"


#------------------------------------------------------------------------------
# Send requests to the deployed API
#------------------------------------------------------------------------------
def request_json(url, payload=None):

    data = None if payload is None else json.dumps(payload).encode()

    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"}
    )

    with urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def wait_for_health(base_url, timeout=90):

    deadline = monotonic() + timeout

    while monotonic() < deadline:

        try:
            result = request_json(f"{base_url}/health")

            if result["status"] == "healthy":
                return result

        except (URLError, TimeoutError, ConnectionError):
            pass

        sleep(2)

    raise RuntimeError("API failed to become healthy")


#------------------------------------------------------------------------------
# Verify deployed predictions against the frozen reference
#------------------------------------------------------------------------------
def compare_predictions(actual, expected):

    for key, value in expected.items():

        if not math.isclose(
            actual[key], value,
            rel_tol=1e-7, abs_tol=1e-9
        ):
            raise ValueError(
                f"Prediction mismatch for {key}: "
                f"{actual[key]} != {value}"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8001"
    )

    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    sample = json.loads(
        (SAMPLE_DIR / "example_session.json").read_text()
    )

    reference = json.loads(
        (SAMPLE_DIR / "expected_prediction.json").read_text()
    )

    # Health and artifact integrity
    health = wait_for_health(base_url)

    assert health["model_loaded"]
    assert health["model_version"] == reference["model_version"]

    print("Health check: PASS")

    info = request_json(f"{base_url}/model-info")

    assert info["artifact_sha256"] == reference["artifact_sha256"]
    assert info["n_features"] == 36

    print("Model artifact integrity: PASS")

    # Single prediction
    single = request_json(
        f"{base_url}/predict", sample
    )

    compare_predictions(
        single["prediction"],
        reference["prediction"]
    )

    print("Single prediction parity: PASS")

    # Batch prediction
    batch = request_json(
        f"{base_url}/predict-batch",
        {"sessions": [sample] * 10}
    )

    assert batch["n_predictions"] == 10

    for prediction in batch["predictions"]:

        compare_predictions(
            prediction, reference["prediction"]
        )

    print("Batch prediction parity: PASS")

    # Invalid request
    invalid = {**sample, "n_events": 2}

    try:

        request_json(f"{base_url}/predict", invalid)

    except HTTPError as error:

        assert error.code == 422

    else:

        raise AssertionError("Invalid request accepted")

    print("Invalid input rejection: PASS")
    print("\nAll deployment smoke tests passed.")


if __name__ == "__main__":
    main()
