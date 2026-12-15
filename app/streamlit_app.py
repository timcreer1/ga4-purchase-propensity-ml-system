#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd
import streamlit as st

from src.inference import load_model_artifact
from src.serving import score_sessions, score_feature_frame
from src.explainability import explain_predictions

from app.demo_data import (
    SCENARIOS, get_scenarios, build_session,
    read_batch_csv, load_demo_results
)

st.set_page_config(
    page_title="GA4 Purchase Propensity",
    page_icon="📊",
    layout="wide"
)


#------------------------------------------------------------------------------
# Load the frozen model and aggregate results
#------------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return load_model_artifact()


@st.cache_data
def load_results(artifact_sha256):
    return load_demo_results(artifact_sha256)


artifact, manifest = load_model()
tables, metadata = load_results(manifest["artifact_sha256"])


#------------------------------------------------------------------------------
# Sidebar navigation
#------------------------------------------------------------------------------
st.sidebar.title("GA4 Propensity ML")

page = st.sidebar.radio(
    "Navigation",
    [
        "Session prediction",
        "Batch scoring",
        "Model performance",
        "Model monitoring"
    ]
)

st.sidebar.divider()
st.sidebar.caption(f"Model version: {artifact['model_version']}")
st.sidebar.caption("LightGBM + sigmoid calibration")
st.sidebar.caption("Historical GA4 ecommerce data")
st.sidebar.caption("Prediction horizon: 30 minutes")
st.sidebar.caption("No Google Cloud connection required")


#------------------------------------------------------------------------------
# 1. Individual session prediction
#------------------------------------------------------------------------------
def session_prediction():

    st.title("Purchase propensity")
    st.write(
        "Estimate the probability of a same-session purchase "
        "within 30 minutes of the fifth-event scoring landmark."
    )

    scenario = st.selectbox(
        "Customer session scenario",
        SCENARIOS,
        index=1
    )

    with st.form("session_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            st.subheader("Session behaviour")

            elapsed = st.number_input(
                "Observed session duration (seconds)",
                min_value=5.0, max_value=3600.0,
                value=15.0, step=5.0
            )

            session_number = st.number_input(
                "Customer session number",
                min_value=1, max_value=200, value=2
            )

            device = st.selectbox(
                "Device",
                ["desktop", "mobile", "tablet"]
            )

        with col2:

            st.subheader("Acquisition")

            channel = st.selectbox(
                "Acquisition channel",
                [
                    "Organic search",
                    "Direct",
                    "Paid search",
                    "Referral",
                    "Email"
                ]
            )

            channel_mapping = {
                "Organic search": ("google", "organic"),
                "Direct": ("(direct)", "(none)"),
                "Paid search": ("google", "cpc"),
                "Referral": ("youtube.com", "referral"),
                "Email": ("Newsletter_December_2020", "email")
            }

            location = st.selectbox(
                "Customer location",
                [
                    "Australia — New South Wales",
                    "United States — California",
                    "United Kingdom — England",
                    "Canada — Ontario",
                    "India — Maharashtra"
                ]
            )

        with col3:

            st.subheader("Scoring time")

            hour = st.slider("UTC hour", 0, 23, 10)

            days = {
                "Sunday": 1, "Monday": 2, "Tuesday": 3,
                "Wednesday": 4, "Thursday": 5,
                "Friday": 6, "Saturday": 7
            }

            day = st.selectbox(
                "Day of week (UTC)",
                list(days),
                index=2
            )

        submitted = st.form_submit_button(
            "Predict purchase probability",
            type="primary"
        )

    if not submitted:
        st.info("Configure a synthetic session and generate a prediction.")
        return

    country, region = location.split(" — ")
    source, medium = channel_mapping[channel]

    session = build_session(
        scenario, elapsed, session_number, device,
        hour, days[day], country, region, source, medium
    )

    result = score_sessions(artifact, [session]).iloc[0]

    probability = result["purchase_probability"]
    reference = (
        manifest["calibration_positives"]
        / manifest["calibration_rows"]
    )

    st.divider()
    st.subheader("Prediction results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Purchase probability",
        f"{probability:.2%}"
    )

    c2.metric(
        "Calibration-period prevalence",
        f"{reference:.2%}"
    )

    c3.metric(
        "Probability relative to reference",
        f"{probability / reference:.2f}×"
    )

    st.caption(
        "Estimated propensity, not a guaranteed purchase or an estimate "
        "of the causal effect of an intervention."
    )

    #--------------------------------------------------------------------------
    # Explain the individual prediction
    #--------------------------------------------------------------------------
    X = pd.DataFrame([session.model_dump()])

    contributions, base = explain_predictions(artifact, X)

    explanation = (
    contributions.iloc[0]
    .rename("shap_contribution")
    .rename_axis("feature")
    .reset_index()
)

    explanation["absolute_contribution"] = (
        explanation["shap_contribution"].abs()
    )

    explanation = (
        explanation.sort_values(
            "absolute_contribution", ascending=False
        )
        .head(10)
        .drop(columns="absolute_contribution")
    )

    st.subheader("What contributed to this prediction?")

    left, right = st.columns([2, 1])

    with left:

        st.bar_chart(
            explanation.set_index("feature")["shap_contribution"]
        )

    with right:

        st.dataframe(
            explanation.round(4),
            hide_index=True
        )

    st.caption(
        "Positive and negative SHAP contributions explain the "
        "uncalibrated model in raw log-odds units. "
        "They are not percentage-point probability changes."
    )

    with st.expander("Inspect complete model input"):

        st.json(session.model_dump())

        st.download_button(
            "Download session CSV",
            X.to_csv(index=False),
            file_name="synthetic_session.csv",
            mime="text/csv"
        )


#------------------------------------------------------------------------------
# 2. Batch scoring
#------------------------------------------------------------------------------
def batch_scoring():

    st.title("Batch purchase propensity scoring")

    st.write(
        "Upload up to 1,000 precomputed session feature records "
        "and rank sessions by calibrated purchase probability."
    )

    st.caption(
        "Use synthetic or approved public sample data only. "
        "Do not upload customer identifiers or outcome labels."
    )

    examples = pd.DataFrame(
        list(get_scenarios().values())
    )

    st.download_button(
        "Download example input CSV",
        examples.to_csv(index=False),
        file_name="example_sessions.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload session features",
        type=["csv"]
    )

    if uploaded is None:

        st.subheader("Example session inputs")
        st.dataframe(examples, hide_index=True)

        return

    try:

        df = read_batch_csv(uploaded.getvalue())

        predictions = score_feature_frame(
            artifact, df
        )

    except (ValueError, TypeError) as error:

        st.error(str(error))
        return

    result = predictions.copy()

    result.insert(
        0, "input_row", range(1, len(result) + 1)
    )

    result["model_version"] = artifact["model_version"]

    ranked = result.sort_values(
        "purchase_probability", ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    c1, c2, c3 = st.columns(3)

    c1.metric("Sessions scored", f"{len(ranked):,}")

    c2.metric(
        "Mean purchase probability",
        f"{ranked['purchase_probability'].mean():.2%}"
    )

    c3.metric(
        "Highest probability",
        f"{ranked['purchase_probability'].max():.2%}"
    )

    st.subheader("Ranked session predictions")

    st.dataframe(
        ranked,
        hide_index=True,
        column_config={
            "purchase_probability": st.column_config.NumberColumn(
                "Purchase probability", format="%.4f"
            ),
            "raw_model_score": st.column_config.NumberColumn(
                "Raw model score", format="%.4f"
            )
        }
    )

    st.download_button(
        "Download ranked predictions",
        ranked.to_csv(index=False),
        file_name="purchase_predictions.csv",
        mime="text/csv"
    )


#------------------------------------------------------------------------------
# 3. Held-out model evaluation
#------------------------------------------------------------------------------
def model_performance():

    st.title("Held-out model performance")

    st.caption(
        "Chronological test period: 17–31 January 2021 (UTC). "
        "All model selection and calibration preceded test evaluation."
    )

    metrics = tables["test_model_metrics"].copy()

    selected = metrics[
        metrics["model"].eq("lightgbm_calibrated")
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test sessions", f"{metadata['test_rows']:,}")
    c2.metric("Purchase prevalence", f"{selected['prevalence']:.2%}")
    c3.metric("Average precision", f"{selected['average_precision']:.4f}")
    c4.metric("ROC-AUC", f"{selected['roc_auc']:.4f}")

    st.subheader("Model comparison")

    left, right = st.columns(2)

    with left:

        st.write("Average precision")

        st.bar_chart(
            metrics.set_index("model")["average_precision"]
        )

    with right:

        st.write("Brier score — lower is better")

        st.bar_chart(
            metrics.set_index("model")["brier_score"]
        )

    st.dataframe(
        metrics[[
            "model", "average_precision", "roc_auc",
            "brier_score", "log_loss", "mean_prediction"
        ]].round(6),
        hide_index=True
    )

    st.info(
        "Logistic Regression performed better on the final test partition. "
        "The LightGBM model remains frozen because it was selected using "
        "the earlier tuning partition."
    )

    #--------------------------------------------------------------------------
    # Ranking and reliability
    #--------------------------------------------------------------------------
    st.subheader("Ranking performance")

    ranking = tables["test_ranking_metrics"]

    ranking = ranking[
        ranking["model"].eq("lightgbm_calibrated")
    ].copy()

    top_100 = ranking[
        ranking["cutoff"].eq("top_100")
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Precision@100", f"{top_100['precision_at_k']:.1%}")
    c2.metric("Lift@100", f"{top_100['lift_at_k']:.2f}×")
    c3.metric("Purchases captured", int(top_100["positives_captured"]))

    ranking["precision_pct"] = ranking["precision_at_k"] * 100

    left, right = st.columns(2)

    with left:
        st.write("Precision at review cutoffs (%)")
        st.bar_chart(ranking.set_index("cutoff")["precision_pct"])

    with right:
        st.write("Lift at review cutoffs")
        st.bar_chart(ranking.set_index("cutoff")["lift_at_k"])

    st.subheader("Calibrated probability reliability")

    reliability = tables["test_calibration_reliability"]

    reliability = reliability[
        reliability["model"].eq("lightgbm_calibrated")
    ].sort_values("mean_prediction").copy()

    reliability["perfect_calibration"] = reliability["mean_prediction"]

    st.line_chart(
        reliability,
        x="mean_prediction",
        y=["observed_rate", "perfect_calibration"]
    )

    st.caption(
        "Observed purchase rates compared with mean calibrated "
        "probabilities across probability quantile bins."
    )

    #--------------------------------------------------------------------------
    # Global explanation and operational performance
    #--------------------------------------------------------------------------
    st.subheader("Global feature importance")

    importance = tables["shap_feature_importance"].head(12)

    st.bar_chart(
        importance.set_index("feature")["mean_abs_shap"]
    )

    st.caption(
        "Mean absolute TreeSHAP contributions from 2,000 "
        "held-out sessions, measured in raw log-odds."
    )

    with st.expander("Feature group ablation results"):

        st.dataframe(
            tables["feature_group_ablation"].round(6),
            hide_index=True
        )

    with st.expander("Local API latency benchmark"):

        st.dataframe(
            tables["api_latency_benchmark"].round(3),
            hide_index=True
        )

        st.caption(
            "Sequential local requests. Not concurrent production load."
        )


#------------------------------------------------------------------------------
# 4. Historical model monitoring
#------------------------------------------------------------------------------
def model_monitoring():

    st.title("Model monitoring")

    st.caption(
        "Historical replay with weekly monitoring windows. "
        "This page does not represent live customer traffic."
    )

    summary = tables["monitoring_summary"].copy()

    summary["window"] = pd.to_datetime(
        summary["window_start"]
    ).dt.strftime("%d %b")

    review_count = summary["review_status"].eq(
        "review_required"
    ).sum()

    c1, c2, c3 = st.columns(3)

    c1.metric("Sessions replayed", f"{summary['n_sessions'].sum():,}")
    c2.metric("Monitoring windows", len(summary))
    c3.metric("Windows requiring review", int(review_count))

    st.subheader("Monitoring window summary")

    st.dataframe(
        summary[[
            "window", "n_sessions", "n_positives",
            "feature_drift_alerts", "prediction_psi",
            "review_status", "review_reasons"
        ]].round(4),
        hide_index=True
    )

    #--------------------------------------------------------------------------
    # Feature drift
    #--------------------------------------------------------------------------
    st.subheader("Feature distribution drift")

    drift = tables["feature_drift"].copy()

    window = st.selectbox(
        "Monitoring window",
        summary["window_start"].tolist(),
        format_func=lambda value: pd.Timestamp(value).strftime("%d %B %Y")
    )

    selected = drift[
        drift["window_start"].eq(window)
        & drift["model_input"]
    ].sort_values("psi", ascending=False)

    st.bar_chart(
        selected.head(12).set_index("feature")["psi"]
    )

    st.dataframe(
        selected[[
            "feature", "psi", "missing_rate_change",
            "unseen_category_rate", "status", "reasons"
        ]].round(4),
        hide_index=True
    )

    st.caption(
        "PSI ≥ 0.10: warning. PSI ≥ 0.25: alert. "
        "Thresholds are configurable monitoring heuristics."
    )

    #--------------------------------------------------------------------------
    # Prediction drift and delayed outcome performance
    #--------------------------------------------------------------------------
    st.subheader("Prediction drift and model performance")

    left, right = st.columns(2)

    with left:

        st.write("Prediction PSI")

        st.bar_chart(
            summary.set_index("window")["prediction_psi"]
        )

    with right:

        st.write("Settled outcome average precision")

        st.bar_chart(
            summary.set_index("window")["average_precision"].dropna()
        )

    performance = tables["performance_monitoring"].copy()

    performance["window"] = pd.to_datetime(
        performance["window_start"]
    ).dt.strftime("%d %b")

    st.dataframe(
        performance[[
            "window", "snapshot", "mature_labels",
            "pending_labels", "label_coverage",
            "average_precision", "status"
        ]].round(4),
        hide_index=True
    )

    st.caption(
        "Performance metrics require sufficient mature outcomes. "
        "The final partial window has insufficient positive outcomes."
    )

    #--------------------------------------------------------------------------
    # Data quality
    #--------------------------------------------------------------------------
    st.subheader("Data quality alerts")

    quality = tables["data_quality_monitoring"]

    alerts = quality[quality["violations"].gt(0)]

    if alerts.empty:
        st.success("No data quality violations detected")

    else:

        st.dataframe(
            alerts[[
                "period", "check", "n_sessions",
                "violations", "violation_rate", "status"
            ]],
            hide_index=True
        )

    st.info(
        "Feature drift requires investigation, not automatic retraining. "
        "No model changes were made during the historical replay."
    )


#------------------------------------------------------------------------------
# Render the selected application page
#------------------------------------------------------------------------------
pages = {
    "Session prediction": session_prediction,
    "Batch scoring": batch_scoring,
    "Model performance": model_performance,
    "Model monitoring": model_monitoring
}

pages[page]()

st.divider()
st.caption(
    "GA4 Purchase Propensity ML System | "
    "Historical proof of concept | Model v1.0.0"
)
