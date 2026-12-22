"""Next-Day Backlog Forecast — model prediction + what-if capacity simulator."""

from datetime import datetime

import pandas as pd
import streamlit as st

from components.charts import importance_chart
from utils.data_loader import FEATURES, load_data, load_models, model_frame

st.title("🔮 Next-Day Backlog Forecast")
st.markdown(
    "ML-powered forecast of whether the central healthcare system will experience "
    "next-day backlog growth (net daily intake above zero). Switch between the "
    "Random Forest baseline and XGBoost models, then run a what-if capacity "
    "simulation."
)

df = load_data()
models = load_models()

# -----------------------------------------------------------------------------
# Sidebar settings
# -----------------------------------------------------------------------------
st.sidebar.header("🤖 Forecast Settings")
selected_model_name = st.sidebar.selectbox(
    "Active Forecasting Model",
    list(models.keys()),
    index=0,
)
active_model = models[selected_model_name]

st.sidebar.divider()
st.sidebar.caption(
    "Target = tomorrow's backlog. Features include the current load, custody "
    "counts, intake, 1/3/7-day load lags, rolling 7-day load, and day of week."
)

# -----------------------------------------------------------------------------
# Baseline forecast from the latest complete row
# -----------------------------------------------------------------------------
_, X, _ = model_frame(df)
latest_valid = X.iloc[-1]
input_data = latest_valid[FEATURES].to_frame().T

st.subheader(f"Baseline Forecast — {selected_model_name}")
prediction = active_model.predict(input_data)[0]
probabilities = active_model.predict_proba(input_data)[0]

pred_col1, pred_col2 = st.columns([1, 2])

with pred_col1:
    latest_date = df.loc[X.index[-1], "Date"]
    st.markdown(f"**Based on {latest_date.date()}**")
    if prediction == 1:
        st.error(
            f"⚠️ **High Risk: Next-Day Backlog Expected**\n\n"
            f"**{selected_model_name}** Confidence: **{probabilities[1] * 100:.1f}%**"
        )
    else:
        st.success(
            f"✅ **Normal Operations: Net Relief Expected**\n\n"
            f"**{selected_model_name}** Confidence: **{probabilities[0] * 100:.1f}%**"
        )

    other_model_name = [k for k in models.keys() if k != selected_model_name][0]
    other_model = models[other_model_name]
    other_pred = other_model.predict(input_data)[0]
    other_prob = other_model.predict_proba(input_data)[0]
    other_label = "⚠️ Backlog" if other_pred == 1 else "✅ Net Relief"
    st.caption(
        f"**{other_model_name} Comparison:** {other_label} "
        f"({max(other_prob) * 100:.1f}% confidence)"
    )

with pred_col2:
    st.markdown(f"**Interactive 'What-If' Capacity Simulator ({selected_model_name})**")
    sim_cbp = st.slider(
        "Simulated CBP Custody Count",
        0,
        int(df["Children in CBP custody"].max() * 1.5),
        int(latest_valid["Children in CBP custody"]),
    )
    sim_hhs = st.slider(
        "Simulated HHS Care Count",
        0,
        int(df["Children in HHS Care"].max() * 1.5),
        int(latest_valid["Children in HHS Care"]),
    )
    sim_intake = st.slider(
        "Simulated Net Daily Intake",
        int(df["Net Daily Intake"].min()),
        int(df["Net Daily Intake"].max()),
        int(latest_valid["Net Daily Intake"]),
    )

    sim_input = input_data.copy()
    sim_input["Children in CBP custody"] = sim_cbp
    sim_input["Children in HHS Care"] = sim_hhs
    sim_input["Total System Load"] = sim_cbp + sim_hhs
    sim_input["Net Daily Intake"] = sim_intake

    sim_pred = active_model.predict(sim_input)[0]
    sim_prob = active_model.predict_proba(sim_input)[0]

    st.info(
        f"**Simulated Total Load:** {sim_cbp + sim_hhs:,} children  |  "
        f"**Predicted Outcome:** {'⚠️ Backlog Building' if sim_pred == 1 else '✅ Net Relief'} "
        f"({max(sim_prob) * 100:.1f}% confidence)"
    )

    if st.button("💾 Save this simulation to the Prediction Log"):
        st.session_state.setdefault("prediction_log", []).append(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model": selected_model_name,
                "cbp_custody": sim_cbp,
                "hhs_care": sim_hhs,
                "total_load": sim_cbp + sim_hhs,
                "net_daily_intake": sim_intake,
                "prediction": "Backlog" if sim_pred == 1 else "Net Relief",
                "confidence": f"{max(sim_prob) * 100:.1f}%",
            }
        )
        st.success("Saved to the Prediction Log!")

st.divider()

# -----------------------------------------------------------------------------
# Feature importance
# -----------------------------------------------------------------------------
st.subheader(f"Feature Importance ({selected_model_name})")
st.plotly_chart(
    importance_chart(active_model, FEATURES), use_container_width=True
)
