"""Shared KPI cards and status banners used across pages."""

import streamlit as st


def render_kpi_cards(latest, prev):
    """Render the four headline capacity metrics with deltas vs. the previous day."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Total System Load",
        f"{int(latest['Total System Load']):,}",
        f"{int(latest['Total System Load'] - prev['Total System Load']):+,}",
    )
    col2.metric(
        "Children in CBP Custody",
        f"{int(latest['Children in CBP custody']):,}",
        f"{int(latest['Children in CBP custody'] - prev['Children in CBP custody']):+,}",
    )
    col3.metric(
        "Children in HHS Care",
        f"{int(latest['Children in HHS Care']):,}",
        f"{int(latest['Children in HHS Care'] - prev['Children in HHS Care']):+,}",
    )
    col4.metric(
        "Net Daily Intake",
        f"{int(latest['Net Daily Intake']):+,}",
        "Backlog Building" if latest["Net Daily Intake"] > 0 else "Net Relief",
    )


def risk_banner(high_risk_models):
    """Show an alert or all-clear banner based on next-day backlog risk."""
    if high_risk_models:
        st.error(
            "⚠️ **Capacity Alert:** next-day **backlog growth** forecast by "
            + ", ".join(high_risk_models)
            + "."
        )
    else:
        st.success("✅ **Capacity Status:** all models forecast next-day **net relief** — no backlog expected.")
