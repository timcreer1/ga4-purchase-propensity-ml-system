#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator


#------------------------------------------------------------------------------
# Fit sigmoid calibration without refitting the selected model
#------------------------------------------------------------------------------
def fit_sigmoid_calibrator(model, X_cal, y_cal):

    y_cal = np.asarray(y_cal)

    if set(np.unique(y_cal)) != {0, 1}:
        raise ValueError("Calibration requires both outcome classes")

    original_predictions = model.predict_proba(X_cal)[:, 1].copy()

    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method="sigmoid",
        ensemble=False
    )

    calibrator.fit(X_cal, y_cal)

    updated_predictions = model.predict_proba(X_cal)[:, 1]

    if not np.allclose(
        original_predictions, updated_predictions,
        rtol=0, atol=1e-12
    ):
        raise ValueError("Underlying model changed during calibration")

    calibrated = calibrator.predict_proba(X_cal)[:, 1]

    if not np.isfinite(calibrated).all():
        raise ValueError("Non-finite calibrated probabilities")

    if ((calibrated < 0) | (calibrated > 1)).any():
        raise ValueError("Calibrated probabilities outside valid range")

    return calibrator


#------------------------------------------------------------------------------
# Construct reliability tables
#------------------------------------------------------------------------------
def calibration_table(y_true, y_prob, model_name, n_bins=10):

    df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "probability": np.asarray(y_prob)
    })

    df["bin"] = pd.qcut(
        df["probability"],
        q=n_bins,
        duplicates="drop"
    )

    result = (
        df.groupby("bin", observed=True)
        .agg(
            n_sessions=("actual", "size"),
            purchases=("actual", "sum"),
            mean_prediction=("probability", "mean"),
            observed_rate=("actual", "mean")
        )
        .reset_index()
    )

    result["bin"] = result["bin"].astype(str)
    result["model"] = model_name

    result["calibration_gap"] = (
        result["mean_prediction"] - result["observed_rate"]
    )

    return result
