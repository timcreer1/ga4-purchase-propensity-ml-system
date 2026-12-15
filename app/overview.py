#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import pandas as pd
import streamlit as st

from app.charts import metric_card, horizontal_chart

REPO_URL = "https://github.com/timcreer1/ga4-purchase-propensity-ml-system"


#------------------------------------------------------------------------------
# Project overview and headline results
#------------------------------------------------------------------------------
def render_overview(tables, metadata, manifest):

    st.caption("MACHINE LEARNING SYSTEM  /  ECOMMERCE ANALYTICS")

    st.title("Purchase Propensity Intelligence")

    st.write(
        "Predicting customer purchase intent using point-in-time "
        "behavioural features, calibrated machine learning and "
        "reproducible model serving."
    )

    st.caption(
        "Timothy Creer | Master of Data Science (Machine Learning) | "
        "University of Sydney"
    )

    # Direct navigation to the interactive demonstrations
    c1, c2, c3 = st.columns(3)

    c1.button(
        "Try a prediction",
        type="primary",
        width="stretch",
        on_click=lambda: st.session_state.update(
            navigation="Session prediction"
        )
    )

    c2.button(
        "Explore model results",
        width="stretch",
        on_click=lambda: st.session_state.update(
            navigation="Model performance"
        )
    )

    c3.button(
        "Inspect model monitoring",
        width="stretch",
        on_click=lambda: st.session_state.update(
            navigation="Model monitoring"
        )
    )

    ranking = tables["test_ranking_metrics"]

    ranking = ranking[
        ranking["model"].eq("lightgbm_calibrated")
    ].copy()

    top_100 = ranking[ranking["cutoff"].eq("top_100")].iloc[0]

    metrics = tables["test_model_metrics"]

    selected = metrics[
        metrics["model"].eq("lightgbm_calibrated")
    ].iloc[0]

    latency = tables["api_latency_benchmark"]

    single_latency = latency[
        latency["batch_size"].eq(1)
    ].iloc[0]["p95_latency_ms"]

    with st.container(border=True):

        st.markdown("**PROJECT SCALE**")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Source events", "4.30M")
        c2.metric("Eligible sessions", "229,239")
        c3.metric("Model features", len(manifest["feature_columns"]))
        c4.metric("Test sessions", f"{metadata['test_rows']:,}")

    st.subheader("Predictive and operational performance")

    c1, c2, c3, c4 = st.columns(4)

    metric_card(
        c1, "Precision at 100",
        f"{top_100['precision_at_k']:.1%}"
    )

    metric_card(
        c2, "Lift at 100",
        f"{top_100['lift_at_k']:.2f}×"
    )

    metric_card(
        c3, "ROC-AUC",
        f"{selected['roc_auc']:.3f}"
    )

    metric_card(
        c4, "Local API P95",
        f"{single_latency:.1f} ms"
    )

    left, right = st.columns([3, 2])

    with left:

        with st.container(border=True):

            st.markdown("**Ranking effectiveness**")

            plot = ranking[["cutoff", "precision_at_k"]].copy()

            plot["cutoff"] = plot["cutoff"].map({
                "top_100": "Top 100",
                "top_250": "Top 250",
                "top_1pct": "Top 1%",
                "top_2pct": "Top 2%",
                "top_5pct": "Top 5%"
            })

            baseline = pd.DataFrame([{
                "cutoff": "All test sessions",
                "precision_at_k": selected["prevalence"]
            }])

            plot = pd.concat([plot, baseline], ignore_index=True)

            plot["purchase_rate_pct"] = plot["precision_at_k"] * 100

            horizontal_chart(
                plot, "cutoff", "purchase_rate_pct",
                "Observed purchase rate (%)"
            )

    with right:

        with st.container(border=True):

            st.markdown("**Key findings**")

            st.markdown(
                f"**{int(top_100['positives_captured'])} future purchases** "
                "were captured among the 100 highest-scored test sessions."
            )

            st.markdown(
                "**Probability calibration** substantially reduced "
                "forecasting error while preserving ranking."
            )

            st.markdown(
                "**Logistic Regression** outperformed the selected "
                "LightGBM model on the final holdout. The frozen model "
                "was retained to preserve evaluation independence."
            )

            st.caption(
                "Results measure predictive propensity, "
                "not incremental conversion uplift."
            )

    #--------------------------------------------------------------------------
    # Architecture
    #--------------------------------------------------------------------------
    st.subheader("End-to-end ML architecture")

    with st.expander("Explore the system architecture", expanded=False):

        st.graphviz_chart('''
        digraph {
            graph [
                rankdir=TB,
                bgcolor="transparent",
                pad=0.15,
                nodesep=0.25,
                ranksep=0.35
            ]

            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#EAF0F6",
                color="#CBD5E1",
                fontcolor="#0F172A",
                fontname="Helvetica",
                fontsize=11,
                margin="0.18,0.12"
            ]

            edge [color="#64748B", arrowsize=0.65]

            source [label="Public GA4 events"]
            sql [label="BigQuery\\nPoint-in-time features"]
            data [label="Chronological datasets"]
            train [label="Training and tuning"]
            cal [label="Sigmoid calibration"]

            model [
                label="Frozen inference artifact",
                fillcolor="#0F766E",
                fontcolor="white",
                color="#0F766E"
            ]

            evaluation [label="Holdout evaluation"]
            batch [label="Batch inference"]
            api [label="FastAPI / Docker"]
            app [label="Streamlit"]
            monitor [label="Historical monitoring"]

            source -> sql -> data -> train -> cal -> model

            model -> evaluation
            model -> batch
            model -> api
            model -> app
            batch -> monitor

            {rank=same; evaluation; batch; api; app}
        }
        ''')

        st.caption(
            "BigQuery · Python · scikit-learn · LightGBM · TreeSHAP · "
            "FastAPI · Docker · Streamlit · GitHub Actions"
        )

    #--------------------------------------------------------------------------
    # Demonstration guide
    #--------------------------------------------------------------------------
    st.subheader("Explore the system")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):
            st.markdown("**01 — Session prediction**")
            st.write(
                "Explore calibrated probabilities and individual "
                "prediction explanations."
            )

        with st.container(border=True):
            st.markdown("**02 — Batch scoring**")
            st.write(
                "Score and rank up to 1,000 precomputed session records."
            )

    with c2:

        with st.container(border=True):
            st.markdown("**03 — Model performance**")
            st.write(
                "Inspect independent test results, calibration "
                "and global feature importance."
            )

        with st.container(border=True):
            st.markdown("**04 — Model monitoring**")
            st.write(
                "Investigate historical drift, delayed outcomes "
                "and data quality alerts."
            )

    st.link_button("View GitHub repository", REPO_URL)

    st.caption(
        "Historical proof of concept. No live customer traffic "
        "or Google Cloud credentials are required."
    )
