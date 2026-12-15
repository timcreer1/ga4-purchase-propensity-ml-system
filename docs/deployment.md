# Model Deployment

## 1. Requirements

- Python 3.12
- Docker
- Frozen purchase propensity model version 1.0.0

No Google Cloud credentials or raw GA4 datasets are required for inference.

## 2. Local API

From the project root:

    python -m pip install -r requirements-runtime.txt

    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

Swagger documentation:

http://127.0.0.1:8000/docs

## 3. Docker deployment

    docker build -t ga4-propensity:1.0.0 .

    docker run --rm \
        -p 127.0.0.1:8001:8000 \
        --read-only \
        --tmpfs /tmp \
        ga4-propensity:1.0.0

## 4. Example prediction

    curl -X POST http://127.0.0.1:8001/predict \
        -H "Content-Type: application/json" \
        -d @data/samples/example_session.json

## 5. API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Model readiness |
| GET | /model-info | Model metadata and feature contract |
| POST | /predict | Individual session prediction |
| POST | /predict-batch | Up to 1,000 session predictions |

## 6. Model integrity

The inference artifact contains the fitted preprocessing pipeline,
LightGBM classifier and sigmoid calibrator.

The artifact checksum and required library versions are validated
during application startup.

Only trusted model artifacts should be loaded because Joblib
deserialisation can execute arbitrary code.

## 7. Continuous integration

GitHub Actions is configured to validate:

- Python 3.12 dependency installation.
- Ubuntu and macOS compatibility.
- Feature and prediction contracts.
- Calibration and SHAP additivity.
- Monitoring and delayed outcome logic.
- Actual distributed model prediction parity.
- Docker build and API smoke tests.

## 8. Deployment limitations

The API consumes precomputed point-in-time session features,
not raw GA4 event streams.

The Docker container runs as a non-root user and does not
require access to local datasets or Google Cloud credentials.

The current API is intended for local demonstration and does
not implement authentication, HTTPS termination or rate limiting.

The model is a historical proof of concept, not a validated
live production service.


## 9. Interactive Streamlit application

Install dependencies:

    python -m pip install -r app/requirements.txt

Launch the application:

    python -m streamlit run app/streamlit_app.py

The application includes five pages:

- Executive overview and system architecture.
- Individual session prediction and TreeSHAP explanations.
- Validated batch prediction.
- Independent model performance.
- Historical model monitoring and feature drift heatmaps.

The application loads the frozen model directly using the
shared validated inference functions.

No separate API server or Google Cloud connection is required.

Uploaded demonstration files should contain synthetic or
approved public data only.
