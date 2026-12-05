import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# Page configuration
st.set_page_config(page_title="System Capacity & Care Load Analytics", layout="wide")

# Load cleaned dataset & engineer lag features matching model_training.py
@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_care_load_data.csv')
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Replicate exact lag features used during model training
    df['Load_Lag_1'] = df['Total System Load'].shift(1)
    df['Load_Lag_3'] = df['Total System Load'].shift(3)
    df['Load_Lag_7'] = df['Total System Load'].shift(7)
    df['Intake_Lag_1'] = df['Net Daily Intake'].shift(1)
    df['Rolling_7_Load'] = df['Total System Load'].shift(1).rolling(window=7).mean()
    df['Day_of_Week'] = df['Date'].dt.dayofweek
    return df

@st.cache_resource
def load_models():
    rf = joblib.load('random_forest_backlog_model.pkl')
    xgb = joblib.load('xgboost_backlog_model.pkl')
    return {
        "XGBoost (Advanced)": xgb,
        "Random Forest (Baseline)": rf
    }

df = load_data()
models = load_models()

# Title and description
st.title("System Capacity & Care Load Analytics")
st.markdown("Daily operational metrics, capacity utilization, and ML-powered backlog forecasting for Unaccompanied Children.")

# Sidebar Controls
st.sidebar.header("Filter Timeline")
min_date = df['Date'].min().date()
max_date = df['Date'].max().date()
date_range = st.sidebar.date_input("Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

if len(date_range) == 2:
    filtered_df = df[(df['Date'].dt.date >= date_range[0]) & (df['Date'].dt.date <= date_range[1])].copy()
else:
    filtered_df = df.copy()

filtered_df['7-Day Rolling Load'] = filtered_df['Total System Load'].rolling(window=7).mean()

st.sidebar.divider()
st.sidebar.header("ML Model Settings")
selected_model_name = st.sidebar.selectbox(
    "Active Forecasting Model",
    list(models.keys()),
    index=0
)
active_model = models[selected_model_name]

# --- 1. KPI Summary Cards ---
st.subheader("Key Capacity Indicators (Latest Selected Date)")
latest = filtered_df.iloc[-1]
prev = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total System Load", f"{int(latest['Total System Load']):,}", f"{int(latest['Total System Load'] - prev['Total System Load']):+,}")
col2.metric("Children in CBP Custody", f"{int(latest['Children in CBP custody']):,}", f"{int(latest['Children in CBP custody'] - prev['Children in CBP custody']):+,}")
col3.metric("Children in HHS Care", f"{int(latest['Children in HHS Care']):,}", f"{int(latest['Children in HHS Care'] - prev['Children in HHS Care']):+,}")
col4.metric("Net Daily Intake", f"{int(latest['Net Daily Intake']):+,}", "Backlog Building" if latest['Net Daily Intake'] > 0 else "Net Relief")

st.divider()

# --- 2. Machine Learning Forecast & What-If Simulator ---
st.subheader(f"ML Forecast: Next-Day Capacity Strain ({selected_model_name})")

features = [
    'Total System Load', 'Children in CBP custody', 'Children in HHS Care',
    'Net Daily Intake', 'Load_Lag_1', 'Load_Lag_3', 'Load_Lag_7',
    'Intake_Lag_1', 'Rolling_7_Load', 'Day_of_Week'
]

valid_rows = df.dropna(subset=features)
latest_valid = valid_rows.iloc[-1]
input_data = pd.DataFrame([latest_valid[features]])

pred_col1, pred_col2 = st.columns([1, 2])

with pred_col1:
    st.markdown(f"**Baseline Forecast (Based on {latest_valid['Date'].date()})**")
    
    # Active model prediction
    prediction = active_model.predict(input_data)[0]
    probabilities = active_model.predict_proba(input_data)[0]
    
    if prediction == 1:
        st.error(f"⚠️ **High Risk: Next-Day Backlog Expected**\n\n**{selected_model_name}** Confidence: **{probabilities[1]*100:.1f}%**")
    else:
        st.success(f"✅ **Normal Operations: Net Relief Expected**\n\n**{selected_model_name}** Confidence: **{probabilities[0]*100:.1f}%**")
    
    # Side-by-side comparison with the other model
    other_model_name = [k for k in models.keys() if k != selected_model_name][0]
    other_model = models[other_model_name]
    other_pred = other_model.predict(input_data)[0]
    other_prob = other_model.predict_proba(input_data)[0]
    other_label = "⚠️ Backlog" if other_pred == 1 else "✅ Net Relief"
    st.caption(f"**{other_model_name} Comparison:** {other_label} ({max(other_prob)*100:.1f}% confidence)")

with pred_col2:
    st.markdown(f"**Interactive 'What-If' Capacity Simulator ({selected_model_name})**")
    sim_cbp = st.slider("Simulated CBP Custody Count", 0, int(df['Children in CBP custody'].max() * 1.5), int(latest_valid['Children in CBP custody']))
    sim_hhs = st.slider("Simulated HHS Care Count", 0, int(df['Children in HHS Care'].max() * 1.5), int(latest_valid['Children in HHS Care']))
    sim_intake = st.slider("Simulated Net Daily Intake", int(df['Net Daily Intake'].min()), int(df['Net Daily Intake'].max()), int(latest_valid['Net Daily Intake']))
    
    sim_input = input_data.copy()
    sim_input['Children in CBP custody'] = sim_cbp
    sim_input['Children in HHS Care'] = sim_hhs
    sim_input['Total System Load'] = sim_cbp + sim_hhs
    sim_input['Net Daily Intake'] = sim_intake
    
    sim_pred = active_model.predict(sim_input)[0]
    sim_prob = active_model.predict_proba(sim_input)[0]
    
    st.info(
        f"**Simulated Total Load:** {sim_cbp + sim_hhs:,} children  |  "
        f"**Predicted Outcome:** {'⚠️ Backlog Building' if sim_pred == 1 else '✅ Net Relief'} "
        f"({max(sim_prob)*100:.1f}% confidence)"
    )

st.divider()

# --- 3. Charts ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Total System Load & 7-Day Rolling Trend")
    fig_load = px.line(
        filtered_df,
        x='Date',
        y=['Total System Load', '7-Day Rolling Load'],
        labels={'value': 'Number of Children', 'variable': 'Metric'},
        color_discrete_map={'Total System Load': '#94a3b8', '7-Day Rolling Load': '#2563eb'}
    )
    st.plotly_chart(fig_load, use_container_width=True)

with col_right:
    st.subheader("Custody Breakdown: CBP vs. HHS Care")
    fig_split = px.area(
        filtered_df,
        x='Date',
        y=['Children in CBP custody', 'Children in HHS Care'],
        labels={'value': 'Number of Children', 'variable': 'Agency'}
    )
    st.plotly_chart(fig_split, use_container_width=True)

st.subheader("Daily Inflow (Apprehensions) vs. Outflow (HHS Discharges)")
fig_flow = px.line(
    filtered_df,
    x='Date',
    y=['Children apprehended and placed in CBP custody*', 'Children discharged from HHS Care'],
    labels={'value': 'Number of Children', 'variable': 'Flow Type'},
    color_discrete_map={
        'Children apprehended and placed in CBP custody*': '#ef4444',
        'Children discharged from HHS Care': '#10b981'
    }
)
st.plotly_chart(fig_flow, use_container_width=True)

# --- 4. Model Evaluation & Historical Data ---
col_imp, col_cm = st.columns(2)

with col_imp:
    st.subheader(f"Feature Importance ({selected_model_name})")
    imp_df = pd.DataFrame({
        'Feature': features,
        'Importance': active_model.feature_importances_
    }).sort_values('Importance', ascending=True)
    fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h')
    st.plotly_chart(fig_imp, use_container_width=True)

with col_cm:
    if "XGBoost" in selected_model_name:
        st.subheader("XGBoost Confusion Matrix")
        st.image("images/xgb_confusion_matrix.png", use_container_width=True)
    else:
        st.subheader("Random Forest Confusion Matrix")
        st.image("images/rf_confusion_matrix.png", use_container_width=True)

with st.expander("View Filtered Historical Data"):
    st.dataframe(filtered_df.sort_values('Date', ascending=False), use_container_width=True)