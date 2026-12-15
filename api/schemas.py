#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
from pydantic import BaseModel, ConfigDict, Field

from src.input_schema import SessionFeatures, MAX_BATCH_SIZE


#------------------------------------------------------------------------------
# Batch prediction request
#------------------------------------------------------------------------------
class BatchRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    sessions: list[SessionFeatures] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE
    )


#------------------------------------------------------------------------------
# Prediction responses
#------------------------------------------------------------------------------
class Prediction(BaseModel):

    purchase_probability: float = Field(ge=0, le=1)
    raw_model_score: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):

    model_version: str
    prediction_horizon_minutes: int
    prediction: Prediction


class BatchResponse(BaseModel):

    model_version: str
    prediction_horizon_minutes: int
    n_predictions: int
    predictions: list[Prediction]
