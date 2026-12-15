#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
from contextlib import asynccontextmanager
from time import perf_counter
import logging

from fastapi import FastAPI, HTTPException, Request

from src.inference import load_model_artifact
from src.input_schema import SessionFeatures, MAX_BATCH_SIZE
from src.serving import score_sessions

from api.schemas import (
    BatchRequest, PredictionResponse, BatchResponse
)

logger = logging.getLogger("uvicorn.error")


#------------------------------------------------------------------------------
# Load the frozen model once during application startup
#------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app):

    artifact, manifest = load_model_artifact()

    app.state.artifact = artifact
    app.state.manifest = manifest

    logger.info(
        "Loaded model %s, version %s",
        artifact["model_name"],
        artifact["model_version"]
    )

    yield

    app.state.artifact = None
    app.state.manifest = None


app = FastAPI(
    title="GA4 Purchase Propensity API",
    description=(
        "Predict same-session purchase probability within "
        "30 minutes of the fifth-event scoring landmark."
    ),
    version="1.0.0",
    lifespan=lifespan
)


#------------------------------------------------------------------------------
# Health and model metadata endpoints
#------------------------------------------------------------------------------
@app.get("/health")
def health(request: Request):

    artifact = getattr(request.app.state, "artifact", None)

    if artifact is None:
        raise HTTPException(
            status_code=503, detail="Model unavailable"
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": artifact["model_version"]
    }


@app.get("/model-info")
def model_info(request: Request):

    artifact = request.app.state.artifact
    manifest = request.app.state.manifest

    return {
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
        "target": artifact["target_column"],
        "prediction_horizon_minutes":
            artifact["prediction_horizon_minutes"],
        "minimum_observed_events":
            artifact["minimum_observed_events"],
        "n_features": len(artifact["feature_columns"]),
        "feature_columns": artifact["feature_columns"],
        "calibration_method": manifest["calibration_method"],
        "artifact_sha256": manifest["artifact_sha256"],
        "maximum_batch_size": MAX_BATCH_SIZE
    }


#------------------------------------------------------------------------------
# Individual prediction endpoint
#------------------------------------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict(session: SessionFeatures, request: Request):

    start = perf_counter()
    artifact = request.app.state.artifact

    predictions = score_sessions(artifact, [session])

    logger.info(
        "Single prediction completed in %.2f ms",
        (perf_counter() - start) * 1000
    )

    return {
        "model_version": artifact["model_version"],
        "prediction_horizon_minutes":
            artifact["prediction_horizon_minutes"],
        "prediction": predictions.iloc[0].to_dict()
    }


#------------------------------------------------------------------------------
# Batch prediction endpoint
#------------------------------------------------------------------------------
@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):

    start = perf_counter()
    artifact = request.app.state.artifact

    predictions = score_sessions(artifact, batch.sessions)

    logger.info(
        "Scored %s sessions in %.2f ms",
        len(predictions),
        (perf_counter() - start) * 1000
    )

    return {
        "model_version": artifact["model_version"],
        "prediction_horizon_minutes":
            artifact["prediction_horizon_minutes"],
        "n_predictions": len(predictions),
        "predictions": predictions.to_dict("records")
    }
