#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from scripts.tune_models import (
    build_candidates, select_best_candidate
)
from src.calibration import (
    fit_sigmoid_calibrator, calibration_table
)


#------------------------------------------------------------------------------
# Synthetic training and calibration data
#------------------------------------------------------------------------------
@pytest.fixture
def calibration_fixture():

    X, y = make_classification(
        n_samples=1500,
        n_features=5,
        n_informative=3,
        weights=[0.9, 0.1],
        random_state=42
    )

    X_train, X_cal, y_train, y_cal = train_test_split(
        X, y, test_size=0.3,
        stratify=y,
        random_state=42
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ).fit(X_train, y_train)

    return model, X_cal, y_cal


#------------------------------------------------------------------------------
# Candidate and model selection checks
#------------------------------------------------------------------------------
def test_candidate_count():

    assert len(build_candidates()) == 14


def test_unique_candidate_names():

    names = [c["name"] for c in build_candidates()]

    assert len(names) == len(set(names))


def test_selection_uses_average_precision():

    df = pd.DataFrame({
        "model": ["model_a", "model_b"],
        "average_precision": [0.08, 0.12],
        "brier_score": [0.01, 0.10]
    })

    result = select_best_candidate(df)

    assert result["model"] == "model_b"


def test_invalid_selection_rejected():

    df = pd.DataFrame({
        "model": ["model_a"],
        "average_precision": [np.nan]
    })

    with pytest.raises(ValueError):
        select_best_candidate(df)


#------------------------------------------------------------------------------
# Probability calibration checks
#------------------------------------------------------------------------------
def test_calibration_does_not_refit_model(calibration_fixture):

    model, X_cal, y_cal = calibration_fixture

    original_coef = model.coef_.copy()
    original_intercept = model.intercept_.copy()
    original_predictions = model.predict_proba(X_cal).copy()

    fit_sigmoid_calibrator(model, X_cal, y_cal)

    np.testing.assert_array_equal(model.coef_, original_coef)

    np.testing.assert_array_equal(
        model.intercept_, original_intercept
    )

    np.testing.assert_allclose(
        model.predict_proba(X_cal),
        original_predictions
    )


def test_calibrated_probability_range(calibration_fixture):

    model, X_cal, y_cal = calibration_fixture

    calibrator = fit_sigmoid_calibrator(model, X_cal, y_cal)

    predictions = calibrator.predict_proba(X_cal)

    assert predictions.shape == (len(X_cal), 2)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()

    np.testing.assert_allclose(predictions.sum(axis=1), 1)


def test_single_class_calibration_rejected(calibration_fixture):

    model, X_cal, _ = calibration_fixture

    with pytest.raises(ValueError, match="both outcome classes"):

        fit_sigmoid_calibrator(
            model, X_cal, np.zeros(len(X_cal))
        )


def test_calibration_table_reconciles(calibration_fixture):

    model, X_cal, y_cal = calibration_fixture

    probabilities = model.predict_proba(X_cal)[:, 1]

    table = calibration_table(
        y_cal, probabilities, "test_model"
    )

    assert table["n_sessions"].sum() == len(y_cal)
    assert table["purchases"].sum() == y_cal.sum()


def test_serialised_calibration_prediction_parity(
    calibration_fixture, tmp_path
):

    model, X_cal, y_cal = calibration_fixture

    calibrator = fit_sigmoid_calibrator(model, X_cal, y_cal)

    path = tmp_path / "model.joblib"

    joblib.dump(calibrator, path)

    restored = joblib.load(path)

    np.testing.assert_allclose(
        calibrator.predict_proba(X_cal),
        restored.predict_proba(X_cal),
        rtol=0,
        atol=1e-12
    )
