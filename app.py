"""Home page — Executive Dashboard for the Central Healthcare System.

Run with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

# Page configuration applies to the whole multi-page app.
st.set_page_config(
    page_title="Central Healthcare System — Patient Count Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.charts import custody_chart, flow_chart, load_trend_chart  # noqa: E402
from components.kpi import render_kpi_cards, risk_banner  # noqa: E402
from utils.data_loader import FEATURES, filter_by_date, load_data, load_models, model_frame  # noqa: E402

df = load_data()
models = load_models()

# -----------------------------------------------------------------------------
# Sidebar — shared date filter (key persists across all pages)
# -----------------------------------------------------------------------------
st.sidebar.header("🔎 Filter Timeline")
min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Select Date Range",
    [min_date, max_date],
    min_value=min_date,
    max_value=max_date,
    key="date_range",
)
filtered_df = filter_by_date(df, date_range)

st.sidebar.divider()
st.sidebar.header("🤖 ML Models")
st.sidebar.caption(
    "Random Forest (baseline) and XGBoost (advanced) both predict whether the "
    "system will see next-day backlog growth."
)

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.title("🏥 Central Healthcare System — Patient Count Dashboard")
st.markdown(
    "Daily operational metrics, capacity utilization, and ML-powered next-day "
    "backlog forecasting for the central healthcare system "
    "(Unaccompanied Children program). Use the sidebar to filter the timeline; "
    "the filter is shared across every page."
)

# -----------------------------------------------------------------------------
# KPI cards
# -----------------------------------------------------------------------------
st.subheader("Key Capacity Indicators (Latest Selected Date)")
latest = filtered_df.iloc[-1]
prev = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest
render_kpi_cards(latest, prev)

# -----------------------------------------------------------------------------
# Next-day backlog risk snapshot (both models)
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Next-Day Backlog Risk Snapshot")

_, X, _ = model_frame(df)
latest_valid = X.iloc[-1]
input_data = latest_valid[FEATURES].to_frame().T

col_rf, col_xgb = st.columns(2)
high_risk_models = []
for col, (name, model) in zip([col_rf, col_xgb], models.items()):
    with col:
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        label = "⚠️ Backlog Expected" if prediction == 1 else "✅ Net Relief"
        if prediction == 1:
            high_risk_models.append(name)
        st.metric(name, label, f"{max(probabilities) * 100:.1f}% confidence")

risk_banner(high_risk_models)

# -----------------------------------------------------------------------------
# Charts
# -----------------------------------------------------------------------------
st.divider()
left, right = st.columns(2)
with left:
    st.plotly_chart(load_trend_chart(filtered_df), use_container_width=True)
with right:
    st.plotly_chart(custody_chart(filtered_df), use_container_width=True)

st.plotly_chart(flow_chart(filtered_df), use_container_width=True)

st.caption(
    "Data source: cleaned_care_load_data.csv · Models trained on a chronological "
    "80/20 split. Navigate the pages in the sidebar for deeper analysis."
)
