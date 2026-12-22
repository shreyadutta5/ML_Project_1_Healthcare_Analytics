"""Shared Plotly chart builders used across pages."""

import pandas as pd
import plotly.express as px


def load_trend_chart(filtered_df):
    """Total system load with a 7-day rolling average."""
    dff = filtered_df.copy()
    dff["7-Day Rolling Load"] = dff["Total System Load"].rolling(window=7).mean()
    fig = px.line(
        dff,
        x="Date",
        y=["Total System Load", "7-Day Rolling Load"],
        labels={"value": "Number of Children", "variable": "Metric", "Date": "Date"},
        color_discrete_map={"Total System Load": "#94a3b8", "7-Day Rolling Load": "#2563eb"},
    )
    fig.update_layout(legend_title_text="", hovermode="x unified", margin=dict(t=10, b=10))
    return fig


def custody_chart(filtered_df):
    """Stacked area of children in CBP custody vs. HHS Care over time."""
    fig = px.area(
        filtered_df,
        x="Date",
        y=["Children in CBP custody", "Children in HHS Care"],
        labels={"value": "Number of Children", "variable": "Agency", "Date": "Date"},
        color_discrete_map={"Children in CBP custody": "#ef4444", "Children in HHS Care": "#2563eb"},
    )
    fig.update_layout(legend_title_text="", hovermode="x unified", margin=dict(t=10, b=10))
    return fig


def flow_chart(filtered_df):
    """Daily inflow (CBP apprehensions) vs. outflow (HHS discharges)."""
    fig = px.line(
        filtered_df,
        x="Date",
        y=[
            "Children apprehended and placed in CBP custody*",
            "Children discharged from HHS Care",
        ],
        labels={"value": "Number of Children", "variable": "Flow Type", "Date": "Date"},
        color_discrete_map={
            "Children apprehended and placed in CBP custody*": "#ef4444",
            "Children discharged from HHS Care": "#10b981",
        },
    )
    fig.update_layout(legend_title_text="", hovermode="x unified", margin=dict(t=10, b=10))
    return fig


def importance_chart(model, features):
    """Horizontal bar chart of a model's feature importances."""
    imp_df = (
        pd.DataFrame({"Feature": features, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=True)
    )
    fig = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color_discrete_sequence=["#2563eb"],
    )
    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        margin=dict(t=10, b=10),
        xaxis_title="Feature Importance",
        yaxis_title="",
    )
    return fig
