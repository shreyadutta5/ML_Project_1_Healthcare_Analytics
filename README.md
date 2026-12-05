# Live Dashboard : Interactive App view
https://health-care-load-analytics.streamlit.app/

# System Capacity & Care Load Analytics

An end-to-end data analytics and machine learning application designed to monitor daily operational capacity, track custody distribution between Customs and Border Protection (CBP) and Health and Human Services (HHS) Care, and forecast next-day system backlog strain for Unaccompanied Children.

---

## Project Overview & Key Features
Operational bottlenecks occur when daily child apprehensions (inflow) consistently exceed HHS shelter discharges (outflow). This project transforms raw daily operational records into an interactive Streamlit decision-support dashboard featuring:

1. **Real-Time KPI Monitoring:** Tracks Total System Load, CBP Custody counts, HHS Care counts, and Net Daily Intake deltas against the previous day.
2. **Trend & Flow Visualization:** Smooths daily volatility using 7-day rolling averages, visualizes custody share via stacked area charts, and compares daily inflow against outflow.
3. **Dual-Model Next-Day Backlog Forecasting:** Uses supervised machine learning (**XGBoost** and **Random Forest**) trained on temporal lag features to predict whether the system will experience net backlog growth the following day, complete with live model switching and side-by-side confidence comparisons.
4. **Interactive "What-If" Capacity Simulator:** Enables operational planners to adjust simulated CBP custody counts, HHS care counts, and daily intake sliders to test how capacity shifts affect next-day strain probabilities.
5. **Dynamic Model Evaluation:** Automatically updates feature importance rankings and test-set confusion matrices in the UI based on the active model selected in the sidebar.

---

## Repository Structure

```text
Project_1_Healthcare_Analytics/
├── data_pipeline.py                 # Cleans raw data, enforces schema, and creates cleaned_care_load_data.csv
├── model_training.py                # Engineers lag features, trains Logistic Regression, Random Forest & XGBoost
├── evaluate_cm.py                   # Generates test-set confusion matrices for both models inside images/
├── app.py                           # Multi-model Streamlit dashboard with live predictions & What-If simulator
├── cleaned_care_load_data.csv       # Processed dataset used for analytics and model inference
├── random_forest_backlog_model.pkl  # Serialized Random Forest baseline classifier
├── xgboost_backlog_model.pkl        # Serialized XGBoost advanced classifier
├── images/
│   ├── rf_confusion_matrix.png      # Random Forest chronological test confusion matrix
│   ├── xgb_confusion_matrix.png     # XGBoost chronological test confusion matrix
│   ├── dashboard_overview.png       # Screenshot of KPI cards and trend visualizations
│   └── ml_forecast_simulator.png    # Screenshot of live forecast, What-If simulator & feature importance
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
