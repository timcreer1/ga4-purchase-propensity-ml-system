#------------------------------------------------------------------------------
# Imports and project paths
#------------------------------------------------------------------------------
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd
import streamlit as st

from app.charts import (
    metric_card, horizontal_chart, reliability_chart,
    drift_heatmap, feature_label
)

from app.overview import render_overview
from src.input_schema import SessionFeatures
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
st.sidebar.title("Propensity Intelligence")
st.sidebar.caption("ECOMMERCE ML SYSTEM")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Session prediction",
        "Batch scoring",
        "Model performance",
        "Model monitoring"
    ],
    key="navigation"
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

    with st.expander("Configure customer session", expanded=False), \
         st.form("session_prediction_form"):

        scenario = st.selectbox(
            "Customer session scenario",
            SCENARIOS,
            index=1
        )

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

    if submitted or "scored_session" not in st.session_state:

        country, region = location.split(" — ")
        source, medium = channel_mapping[channel]

        session = build_session(
            scenario, elapsed, session_number, device,
            hour, days[day], country, region, source, medium
        )

        st.session_state["scored_session"] = session.model_dump()
        st.session_state["scored_scenario"] = scenario

    session = SessionFeatures.model_validate(
        st.session_state["scored_session"]
    )

    st.caption(
        "Showing latest scored scenario: "
        + st.session_state["scored_scenario"]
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

    metric_card(c1, 
        "Purchase probability",
        f"{probability:.2%}"
    )

    metric_card(c2, 
        "Calibration-period prevalence",
        f"{reference:.2%}"
    )

    metric_card(c3, 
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

    st.subheader("Prediction drivers")
    st.caption("Teal increases the raw model score; amber decreases it.")

    left, right = st.columns([2, 1])

    with left:

        horizontal_chart(
            explanation, "feature", "shap_contribution",
            "SHAP contribution (raw log-odds)",
            signed=True
        )

    with right:

        display_explanation = explanation.copy()
        display_explanation["feature"] = (
            display_explanation["feature"].map(feature_label)
        )

        st.dataframe(
            display_explanation.rename(columns={
                "feature": "Feature",
                "shap_contribution": "Contribution"
            }).round(4),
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

    try:

        if uploaded is None:

            df = examples.copy()

            st.caption(
                "Showing predictions for three synthetic customer scenarios."
            )

            with st.expander("Inspect example feature inputs"):
                st.dataframe(examples, hide_index=True)

        else:

            df = read_batch_csv(uploaded.getvalue())

        predictions = score_feature_frame(artifact, df)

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

    metric_card(c1, "Sessions scored", f"{len(ranked):,}")

    metric_card(c2, 
        "Mean purchase probability",
        f"{ranked['purchase_probability'].mean():.2%}"
    )

    metric_card(c3, 
        "Highest probability",
        f"{ranked['purchase_probability'].max():.2%}"
    )

    st.subheader("Ranked session predictions")

    if uploaded is None:
        ranked["scenario"] = ranked["input_row"].map(
            dict(enumerate(SCENARIOS, start=1))
        )

    plot = ranked.head(20).copy()

    plot["session"] = (
        plot["scenario"] if uploaded is None
        else "Input row " + plot["input_row"].astype(str)
    )

    plot["probability_pct"] = plot["purchase_probability"] * 100

    with st.container(border=True):

        horizontal_chart(
            plot, "session", "probability_pct",
            "Calibrated purchase probability (%)"
        )

    st.caption(
        "Showing up to 20 highest-scored sessions. "
        "The table and download contain all scored sessions."
    )

    display_df = ranked.copy()
    display_df["purchase_probability"] *= 100

    st.dataframe(
        display_df,
        hide_index=True,
        column_config={
            "purchase_probability": st.column_config.NumberColumn(
                "Purchase probability (%)", format="%.2f"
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

    metric_card(c1, "Test sessions", f"{metadata['test_rows']:,}")
    metric_card(c2, "Purchase prevalence", f"{selected['prevalence']:.2%}")
    metric_card(c3, "Average precision", f"{selected['average_precision']:.4f}")
    metric_card(c4, "ROC-AUC", f"{selected['roc_auc']:.4f}")

    st.subheader("Model comparison")

    left, right = st.columns(2)

    with left:

        st.write("Average precision")

        horizontal_chart(
            metrics, "model", "average_precision",
            "Average precision"
        )

    with right:

        st.write("Brier score — lower is better")

        horizontal_chart(
            metrics, "model", "brier_score",
            "Brier score (lower is better)"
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

    metric_card(c1, "Precision@100", f"{top_100['precision_at_k']:.1%}")
    metric_card(c2, "Lift@100", f"{top_100['lift_at_k']:.2f}×")
    metric_card(c3, "Purchases captured", int(top_100["positives_captured"]))

    ranking["precision_pct"] = ranking["precision_at_k"] * 100

    left, right = st.columns(2)

    with left:
        st.write("Precision at review cutoffs (%)")
        horizontal_chart(
            ranking, "cutoff", "precision_pct",
            "Precision (%)"
        )

    with right:
        st.write("Lift at review cutoffs")
        horizontal_chart(
            ranking, "cutoff", "lift_at_k",
            "Lift relative to random selection"
        )

    st.subheader("Calibrated probability reliability")

    reliability = tables["test_calibration_reliability"]

    reliability = reliability[
        reliability["model"].eq("lightgbm_calibrated")
    ].sort_values("mean_prediction").copy()

    reliability["perfect_calibration"] = reliability["mean_prediction"]

    reliability_chart(reliability)

    st.caption(
        "Observed purchase rates compared with mean calibrated "
        "probabilities across probability quantile bins."
    )

    #--------------------------------------------------------------------------
    # Global explanation and operational performance
    #--------------------------------------------------------------------------
    st.subheader("Global feature importance")

    importance = tables["shap_feature_importance"].head(12)

    horizontal_chart(
        importance, "feature", "mean_abs_shap",
        "Mean absolute SHAP contribution"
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

    metric_card(c1, "Sessions replayed", f"{summary['n_sessions'].sum():,}")
    metric_card(c2, "Monitoring windows", len(summary))
    metric_card(c3, "Windows requiring review", int(review_count))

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

    st.caption(
        "The final monitoring window covers only Sunday, "
        "31 January 2021. Calendar-related drift should therefore "
        "be interpreted with caution when comparing this partial "
        "window against the full training period."
    )

    st.caption(
        "The final monitoring window covers only Sunday, "
        "31 January 2021. Calendar-related drift should therefore "
        "be interpreted with caution when comparing this partial "
        "window against the full training period."
    )

    drift = tables["feature_drift"].copy()

    with st.expander("All-feature drift heatmap"):

        drift_heatmap(drift)

        st.caption(
            "PSI relative to training data. "
            "Missingness and unseen-category checks are assessed separately."
        )

    window = st.selectbox(
        "Monitoring window",
        summary["window_start"].tolist(),
        format_func=lambda value: pd.Timestamp(value).strftime("%d %B %Y")
    )

    selected = drift[
        drift["window_start"].eq(window)
        & drift["model_input"]
    ].sort_values("psi", ascending=False)

    horizontal_chart(
        selected.head(12), "feature", "psi",
        "Population Stability Index",
        drift=True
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

        horizontal_chart(
            summary, "window", "prediction_psi",
            "Prediction PSI", drift=True
        )

    with right:

        st.write("Settled outcome average precision")

        horizontal_chart(
            summary, "window", "average_precision",
            "Average precision"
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
    "Overview": lambda: render_overview(tables, metadata, manifest),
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
