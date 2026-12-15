#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import json

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

from src.input_schema import SessionFeatures
from src.inference import load_model_artifact
from src.serving import score_feature_frame
from app.demo_data import (
    get_scenarios, build_session,
    read_batch_csv, load_demo_results
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_DIR / "app/streamlit_app.py"


#------------------------------------------------------------------------------
# Synthetic session and batch validation
#------------------------------------------------------------------------------
def test_synthetic_scenarios():

    scenarios = get_scenarios()

    assert len(scenarios) == 3

    for row in scenarios.values():

        result = SessionFeatures.model_validate(row)
        assert len(result.model_dump()) == 36


def test_default_session_matches_reference():

    sample = json.loads(
        (PROJECT_DIR / "data/samples/example_session.json").read_text()
    )

    session = build_session(
        "Product viewed", 15.0, 2, "desktop",
        10, 3, "Australia", "New South Wales",
        "google", "organic"
    )

    assert session.model_dump() == SessionFeatures.model_validate(
        sample
    ).model_dump()


def test_batch_round_trip():

    df = pd.DataFrame(list(get_scenarios().values()))

    restored = read_batch_csv(
        df.to_csv(index=False).encode()
    )

    artifact, _ = load_model_artifact()

    result = score_feature_frame(artifact, restored)

    assert len(result) == 3
    assert result["purchase_probability"].between(0, 1).all()


def test_unexpected_columns_rejected():

    df = pd.DataFrame(list(get_scenarios().values()))
    df["y_purchase_30m"] = 1

    with pytest.raises(ValueError, match="Unexpected columns"):

        read_batch_csv(df.to_csv(index=False).encode())


def test_missing_columns_rejected():

    df = pd.DataFrame(list(get_scenarios().values()))
    df = df.drop(columns=["n_events"])

    with pytest.raises(ValueError, match="Missing columns"):

        read_batch_csv(df.to_csv(index=False).encode())


def test_oversized_upload_rejected():

    sample = get_scenarios()["Product viewed"]
    df = pd.DataFrame([sample] * 1001)

    with pytest.raises(ValueError, match="maximum"):

        read_batch_csv(df.to_csv(index=False).encode())


#------------------------------------------------------------------------------
# Distributed aggregate results
#------------------------------------------------------------------------------
def test_demo_results_integrity():

    _, manifest = load_model_artifact()

    tables, metadata = load_demo_results(
        manifest["artifact_sha256"]
    )

    assert len(tables) == 12
    assert metadata["test_rows"] == 43997
    assert metadata["test_positives"] == 569

    assert tables["monitoring_summary"]["n_sessions"].sum() == 43997


#------------------------------------------------------------------------------
# Streamlit application integration tests
#------------------------------------------------------------------------------
@pytest.mark.parametrize("page", [
    "Overview",
    "Session prediction",
    "Batch scoring",
    "Model performance",
    "Model monitoring"
])
def test_application_pages(page):

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    app.sidebar.radio[0].set_value(page).run()

    assert len(app.exception) == 0
    assert len(app.title) >= 1


def test_application_prediction():

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    app.sidebar.radio[0].set_value("Session prediction").run()

    assert len(app.exception) == 0

    button = next(
        button for button in app.button
        if button.label == "Predict purchase probability"
    )

    button.click().run()

    assert len(app.exception) == 0

    metric = next(
        metric for metric in app.metric
        if metric.label == "Purchase probability"
    )

    reference = json.loads(
        (PROJECT_DIR / "data/samples/expected_prediction.json").read_text()
    )

    expected = reference["prediction"]["purchase_probability"]

    assert metric.value == f"{expected:.2%}"


#------------------------------------------------------------------------------
# Showcase landing page and automatic demonstration tests
#------------------------------------------------------------------------------
def test_default_landing_page():

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    assert len(app.exception) == 0
    assert app.sidebar.radio[0].value == "Overview"
    assert len(app.metric) >= 8


def test_automatic_session_prediction():

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    app.sidebar.radio[0].set_value("Session prediction").run()

    assert len(app.exception) == 0

    metric = next(
        metric for metric in app.metric
        if metric.label == "Purchase probability"
    )

    reference = json.loads(
        (PROJECT_DIR / "data/samples/expected_prediction.json").read_text()
    )

    expected = reference["prediction"]["purchase_probability"]

    assert metric.value == f"{expected:.2%}"


def test_automatic_batch_prediction():

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    app.sidebar.radio[0].set_value("Batch scoring").run()

    assert len(app.exception) == 0

    metric = next(
        metric for metric in app.metric
        if metric.label == "Sessions scored"
    )

    assert metric.value == "3"


def test_monitoring_windows():

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    app.sidebar.radio[0].set_value("Model monitoring").run()

    assert len(app.exception) == 0

    windows = list(app.selectbox[0].options)

    for window in windows:

        app.selectbox[0].select(window).run()

        assert len(app.exception) == 0


#------------------------------------------------------------------------------
# Overview navigation
#------------------------------------------------------------------------------
@pytest.mark.parametrize("label,destination", [
    ("Try a prediction", "Session prediction"),
    ("Explore model results", "Model performance"),
    ("Inspect model monitoring", "Model monitoring")
])
def test_overview_navigation(label, destination):

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    button = next(
        button for button in app.button
        if button.label == label
    )

    button.click().run()

    assert len(app.exception) == 0
    assert app.sidebar.radio[0].value == destination


#------------------------------------------------------------------------------
# Overview navigation
#------------------------------------------------------------------------------
@pytest.mark.parametrize("label,destination", [
    ("Try a prediction", "Session prediction"),
    ("Explore model results", "Model performance"),
    ("Inspect model monitoring", "Model monitoring")
])
def test_overview_navigation(label, destination):

    app = AppTest.from_file(
        str(APP_PATH), default_timeout=30
    ).run()

    button = next(
        button for button in app.button
        if button.label == label
    )

    button.click().run()

    assert len(app.exception) == 0
    assert app.sidebar.radio[0].value == destination
