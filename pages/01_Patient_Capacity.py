"""Patient Capacity Tracker — CBP vs. HHS Care counts and inflow/outflow flows."""

import pandas as pd
import streamlit as st

from components.charts import custody_chart, flow_chart
from utils.data_loader import filter_by_date, load_data

st.title("👥 Patient Capacity Tracker")
st.markdown(
    "Monitor custody counts across CBP and HHS Care facilities and compare daily "
    "inflow (apprehensions) against outflow (discharges) for the central "
    "healthcare system."
)

df = load_data()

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

# -----------------------------------------------------------------------------
# KPIs
# -----------------------------------------------------------------------------
latest = filtered_df.iloc[-1]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total System Load (Latest)", f"{int(latest['Total System Load']):,}")
k2.metric("Children in CBP Custody (Latest)", f"{int(latest['Children in CBP custody']):,}")
k3.metric("Children in HHS Care (Latest)", f"{int(latest['Children in HHS Care']):,}")
k4.metric("Peak Load in Range", f"{int(filtered_df['Total System Load'].max()):,}")

st.divider()

# -----------------------------------------------------------------------------
# Charts
# -----------------------------------------------------------------------------
st.subheader("Custody Breakdown: CBP vs. HHS Care")
st.plotly_chart(custody_chart(filtered_df), use_container_width=True)

st.subheader("Daily Inflow vs. Outflow")
st.plotly_chart(flow_chart(filtered_df), use_container_width=True)

st.subheader("Average Load by Day of Week")
dff = filtered_df.copy()
dff["Day Name"] = dff["Date"].dt.day_name()
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = dff.groupby("Day Name")["Total System Load"].mean().reindex(day_order)
st.bar_chart(dow)

st.divider()

# -----------------------------------------------------------------------------
# Highest-load days table
# -----------------------------------------------------------------------------
st.subheader("Highest-Load Days in Range")
top_days = (
    filtered_df.nlargest(10, "Total System Load")
    [[
        "Date",
        "Total System Load",
        "Children in CBP custody",
        "Children in HHS Care",
        "Net Daily Intake",
    ]]
    .sort_values("Date", ascending=False)
)
top_days["Date"] = top_days["Date"].dt.date
st.dataframe(top_days, use_container_width=True, hide_index=True)
