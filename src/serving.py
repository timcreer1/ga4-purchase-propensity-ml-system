#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import pandas as pd

from pydantic import ValidationError

from src.feature_schema import TARGET_COL
from src.model_features import MODEL_FEATURES
from src.input_schema import SessionFeatures, MAX_BATCH_SIZE
from src.inference import predict_probabilities


#------------------------------------------------------------------------------
# Validate tabular inference inputs
#------------------------------------------------------------------------------
def validate_feature_frame(df):

    if df.empty:
        raise ValueError("No observations supplied")

    if TARGET_COL in df.columns:
        raise ValueError("Outcome labels are not inference inputs")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate input columns")

    missing = [
        col for col in MODEL_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = df[MODEL_FEATURES].copy()
    X = X.astype(object).where(X.notna(), None)

    sessions = []

    for i, row in enumerate(X.to_dict("records")):

        try:
            sessions.append(SessionFeatures.model_validate(row))

        except ValidationError as error:

            details = error.errors(
                include_input=False,
                include_url=False,
                include_context=False
            )

            raise ValueError(
                f"Invalid feature row {i}: {details}"
            ) from None

    return sessions


#------------------------------------------------------------------------------
# Score validated sessions using the frozen model
#------------------------------------------------------------------------------
def score_sessions(artifact, sessions):

    if not sessions:
        raise ValueError("No sessions supplied")

    X = pd.DataFrame(
        [session.model_dump() for session in sessions],
        columns=MODEL_FEATURES
    )

    predictions = predict_probabilities(artifact, X)

    return predictions.rename(columns={
        "raw_probability": "raw_model_score"
    })


#------------------------------------------------------------------------------
# Batch inference with bounded prediction batches
#------------------------------------------------------------------------------
def score_feature_frame(artifact, df, batch_size=MAX_BATCH_SIZE):

    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError("Invalid batch size")

    if df.empty:
        raise ValueError("No observations supplied")

    frames = []

    for start in range(0, len(df), batch_size):

        chunk = df.iloc[start:start + batch_size]

        sessions = validate_feature_frame(chunk)
        predictions = score_sessions(artifact, sessions)

        predictions.index = chunk.index
        frames.append(predictions)

    return pd.concat(frames)
