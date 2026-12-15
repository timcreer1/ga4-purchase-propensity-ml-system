#------------------------------------------------------------------------------
# Imports and visual styling
#------------------------------------------------------------------------------
import altair as alt
import streamlit as st

PRIMARY = "#0F766E"
SECONDARY = "#64748B"
WARNING = "#B45309"
ALERT = "#B91C1C"
GRID = "#E2E8F0"

FEATURE_LABELS = {
    "top_100": "Top 100",
    "top_250": "Top 250",
    "top_1pct": "Top 1%",
    "top_2pct": "Top 2%",
    "top_5pct": "Top 5%",
    "training_prevalence": "Training baseline",
    "calibration_prevalence": "Calibration baseline",
    "logistic_unweighted": "Logistic Regression",
    "lightgbm_uncalibrated": "LightGBM (raw)",
    "lightgbm_calibrated": "LightGBM (calibrated)",
    "n_distinct_event_names": "Distinct event types",
    "n_page_views": "Page views",
    "geo_country": "Country",
    "score_hour": "Scoring hour",
    "score_day_of_week": "Day of week",
    "ga_session_number": "Session number",
    "engagement_time_per_event": "Engagement per event",
    "engagement_time_msec_sum": "Total engagement",
    "elapsed_seconds_at_score": "Session duration",
    "avg_item_price": "Average item price",
    "max_item_price": "Maximum item price",
    "n_item_rows": "Item rows",
    "n_product_views": "Product views",
    "channel_source": "Acquisition source",
    "channel_medium": "Acquisition medium"
}


#------------------------------------------------------------------------------
# Convert technical feature names to readable labels
#------------------------------------------------------------------------------
def feature_label(name):

    return FEATURE_LABELS.get(
        name, name.replace("_", " ").capitalize()
    )


#------------------------------------------------------------------------------
# Reusable metric card
#------------------------------------------------------------------------------
def metric_card(container, label, value, **kwargs):

    container.metric(
        label, value, border=True, **kwargs
    )


#------------------------------------------------------------------------------
# Ranked horizontal bar chart
#------------------------------------------------------------------------------
def horizontal_chart(df, category, value, xlabel,
                     signed=False, drift=False):

    plot = df[[category, value]].dropna().copy()

    plot["label"] = plot[category].map(feature_label)
    plot["magnitude"] = plot[value].abs()

    plot = plot.sort_values(
        "magnitude", ascending=False
    )

    if signed:

        color = alt.condition(
            alt.datum[value] >= 0,
            alt.value(PRIMARY),
            alt.value(WARNING)
        )

    elif drift:

        plot["severity"] = "Stable"
        plot.loc[plot[value] >= 0.10, "severity"] = "Warning"
        plot.loc[plot[value] >= 0.25, "severity"] = "Alert"

        color = alt.Color(
            "severity:N",
            title="Drift severity",
            scale=alt.Scale(
                domain=["Stable", "Warning", "Alert"],
                range=[PRIMARY, WARNING, ALERT]
            ),
            legend=alt.Legend(orient="top")
        )

    elif category == "model":

        color = alt.condition(
            alt.datum[category] == "lightgbm_calibrated",
            alt.value(PRIMARY),
            alt.value("#94A3B8")
        )

    elif category == "cutoff":

        color = alt.condition(
            alt.datum[category] == "All test sessions",
            alt.value("#94A3B8"),
            alt.value(PRIMARY)
        )

    elif category == "cutoff":

        color = alt.condition(
            alt.datum[category] == "All test sessions",
            alt.value("#94A3B8"),
            alt.value(PRIMARY)
        )

    else:
        color = alt.value(PRIMARY)

    chart = alt.Chart(plot).mark_bar(
        cornerRadiusEnd=3
    ).encode(
        x=alt.X(
            f"{value}:Q",
            title=xlabel,
            axis=alt.Axis(grid=True, gridColor=GRID, tickCount=6)
        ),
        y=alt.Y(
            "label:N",
            title=None,
            sort=plot["label"].tolist(),
            scale=alt.Scale(paddingInner=0.35, paddingOuter=0.15),
            axis=alt.Axis(labelLimit=250, labelOverlap=False)
        ),
        color=color,
        tooltip=[
            alt.Tooltip("label:N", title="Feature"),
            alt.Tooltip(f"{value}:Q", format=".4f")
        ]
    )

    if signed:

        zero = alt.Chart(
            plot.iloc[:1]
        ).mark_rule(
            color=SECONDARY
        ).encode(x=alt.datum(0))

        chart = chart + zero

    chart = chart.properties(
        height=max(220, len(plot) * 32)
    ).configure_view(
        stroke=None
    )

    st.altair_chart(chart, width="stretch")


#------------------------------------------------------------------------------
# Probability reliability chart
#------------------------------------------------------------------------------
def reliability_chart(df):

    plot = df.copy()

    limit = max(
        plot["mean_prediction"].max(),
        plot["observed_rate"].max()
    ) * 1.1

    domain = [0, limit]

    observed = alt.Chart(plot).mark_line(
        point=True,
        color=PRIMARY,
        strokeWidth=2.5
    ).encode(
        x=alt.X(
            "mean_prediction:Q",
            title="Predicted purchase probability",
            scale=alt.Scale(domain=domain),
            axis=alt.Axis(format=".1%")
        ),
        y=alt.Y(
            "observed_rate:Q",
            title="Observed purchase rate",
            scale=alt.Scale(domain=domain),
            axis=alt.Axis(format=".1%")
        ),
        tooltip=[
            alt.Tooltip("mean_prediction:Q", format=".2%"),
            alt.Tooltip("observed_rate:Q", format=".2%"),
            "n_sessions:Q",
            "purchases:Q"
        ]
    )

    reference = alt.Chart(plot).mark_line(
        color=SECONDARY,
        strokeDash=[5, 5]
    ).encode(
        x="mean_prediction:Q",
        y="mean_prediction:Q"
    )

    chart = (reference + observed).properties(
        height=320
    ).configure_view(stroke=None)

    st.altair_chart(chart, width="stretch")


#------------------------------------------------------------------------------
# Compare PSI severity across all historical monitoring windows
#------------------------------------------------------------------------------
def drift_heatmap(df):

    plot = df[df["model_input"]].copy()

    plot["label"] = plot["feature"].map(feature_label)
    plot["window"] = plot["window_start"].str.slice(0, 10)

    plot["severity"] = "Stable"
    plot.loc[plot["psi"] >= 0.10, "severity"] = "Warning"
    plot.loc[plot["psi"] >= 0.25, "severity"] = "Alert"

    feature_order = (
        plot.groupby("label")["psi"].max()
        .sort_values(ascending=False)
        .index.tolist()
    )

    base = alt.Chart(plot).encode(
        x=alt.X(
            "window:O", title="Window starting",
            sort="ascending",
            axis=alt.Axis(labelAngle=0, orient="top")
        ),
        y=alt.Y(
            "label:N", title=None, sort=feature_order,
            axis=alt.Axis(labelLimit=250, labelOverlap=False)
        )
    )

    cells = base.mark_rect(
        stroke="#F8FAFC",
        strokeWidth=2,
        cornerRadius=3
    ).encode(
        color=alt.Color(
            "severity:N",
            title="PSI severity",
            scale=alt.Scale(
                domain=["Stable", "Warning", "Alert"],
                range=["#CCFBF1", "#FDE68A", "#FECACA"]
            ),
            legend=alt.Legend(orient="top")
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Feature"),
            alt.Tooltip("window:O", title="Window"),
            alt.Tooltip("psi:Q", format=".4f"),
            alt.Tooltip("missing_rate_change:Q", format=".2%"),
            alt.Tooltip("unseen_category_rate:Q", format=".2%"),
            "status:N"
        ]
    )

    labels = base.mark_text(
        color="#0F172A",
        fontSize=11
    ).encode(
        text=alt.Text("psi:Q", format=".3f")
    )

    chart = (cells + labels).properties(
        height=len(feature_order) * 24
    ).configure_view(stroke=None)

    st.altair_chart(chart, width="stretch")
