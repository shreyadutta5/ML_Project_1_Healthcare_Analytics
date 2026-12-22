# System Capacity & Care Load Analytics

An end-to-end data analytics and machine learning application designed to monitor daily operational capacity, track custody distribution between Customs and Border Protection (CBP) and Health and Human Services (HHS) Care, and forecast next-day system backlog strain for Unaccompanied Children.

---

## What's New in This Upgrade

The app is now a **multi-page Streamlit website** (was a single 2-page script). It is built on Streamlit's native multi-page architecture: one entry script (`app.py`) plus a `pages/` folder, with shared data loading, models, KPI cards, and charts in `utils/` and `components/`.

**Facilities / pages available:**

| Page | What it does |
|------|--------------|
| **Home** (`app.py`) | Executive dashboard: KPI cards, next-day backlog risk snapshot from both models, load/custody/inflow-outflow charts |
| **Patient Capacity Tracker** | CBP vs. HHS Care custody breakdown, inflow vs. outflow, load by day of week, highest-load days |
| **Next-Day Backlog Forecast** | Model selector (Random Forest / XGBoost), baseline next-day forecast with confidence, interactive what-if capacity simulator, save simulations to a log |
| **Model Comparison & Evaluation** | Side-by-side test-set metrics (accuracy, precision, recall, F1), confusion matrices, feature importance for both models |
| **Historical Data Explorer** | Filterable table of cleaned daily records with CSV export |
| **Prediction & Simulation Log** | History of what-if simulations saved during the session, with CSV export and clear |

---

## Project Overview & Key Features

Operational bottlenecks occur when daily child apprehensions (inflow) consistently exceed HHS shelter discharges (outflow). This project transforms raw daily operational records into an interactive Streamlit decision-support dashboard featuring:

1. **Real-Time KPI Monitoring:** Tracks Total System Load, CBP Custody counts, HHS Care counts, and Net Daily Intake deltas against the previous day.
2. **Trend & Flow Visualization:** Smooths daily volatility using 7-day rolling averages, visualizes custody share via stacked area charts, and compares daily inflow against outflow.
3. **Dual-Model Next-Day Backlog Forecasting:** Uses supervised machine learning (**XGBoost** and **Random Forest**) trained on temporal lag features to predict whether the system will experience net backlog growth the following day, complete with live model switching and side-by-side confidence comparisons.
4. **Interactive "What-If" Capacity Simulator:** Enables operational planners to adjust simulated CBP custody counts, HHS care counts, and daily intake sliders to test how capacity shifts affect next-day strain probabilities.
5. **Dynamic Model Evaluation:** Automatically updates feature importance rankings and test-set confusion matrices in the UI based on the active model selected in the sidebar.
6. **Multi-page navigation:** Shared timeline filter across all pages, session-state prediction log, and CSV exports.

---

## Repository Structure

```text
Project_1_Healthcare_Analytics/
├── app.py                           # Home page — executive dashboard (entry point)
├── pages/
│   ├── 01_Patient_Capacity.py       # CBP vs. HHS capacity tracker
│   ├── 02_ML_Forecast.py            # Next-day backlog forecast + what-if simulator
│   ├── 03_Model_Comparison.py       # RF vs. XGBoost evaluation
│   ├── 04_Historical_Data.py        # Filterable data explorer + CSV export
│   └── 05_Prediction_Log.py         # Simulation history log
├── utils/
│   ├── __init__.py
│   └── data_loader.py               # Shared cached data/model loading & feature engineering
├── components/
│   ├── __init__.py
│   ├── kpi.py                       # Shared KPI cards + risk banner
│   └── charts.py                    # Shared Plotly chart builders
├── data_pipeline.py                 # Cleans raw data, enforces schema, creates cleaned CSV
├── model_training.py                # Engineers lag features, trains Random Forest & XGBoost
├── evaluate_cm.py                   # Generates test-set confusion matrices inside images/
├── cleaned_care_load_data.csv       # Processed dataset used for analytics and model inference
├── random_forest_backlog_model.pkl  # Serialized Random Forest baseline classifier
├── xgboost_backlog_model.pkl        # Serialized XGBoost advanced classifier
├── images/
│   ├── rf_confusion_matrix.png      # Random Forest confusion matrix
│   └── xgb_confusion_matrix.png     # XGBoost confusion matrix
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

---

## How to Run

1. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```
4. Open the URL Streamlit prints (usually `http://localhost:8501`) and navigate between pages using the sidebar.

> **Tip:** the date range chosen in the sidebar is shared across all pages, so your filter follows you as you navigate.

---

## Data & Models

- `cleaned_care_load_data.csv` — cleaned daily operational records produced by `data_pipeline.py` from `HHS_Unaccompanied_Alien_Children_Program.csv`.
- `random_forest_backlog_model.pkl` / `xgboost_backlog_model.pkl` — trained classifiers produced by `model_training.py` (chronological 80/20 split, lag + rolling features).
- `images/` — confusion matrices produced by `evaluate_cm.py`.
