"""Shared data and model loading for the multi-page healthcare dashboard.

Every page imports from here, so the dataset is loaded once per session
(@st.cache_data) and the two trained models are loaded once (@st.cache_resource),
no matter which page the user navigates to.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "cleaned_care_load_data.csv"
RF_MODEL_FILE = BASE_DIR / "random_forest_backlog_model.pkl"
XGB_MODEL_FILE = BASE_DIR / "xgboost_backlog_model.pkl"
IMAGES_DIR = BASE_DIR / "images"

FEATURES = [
    "Total System Load",
    "Children in CBP custody",
    "Children in HHS Care",
    "Net Daily Intake",
    "Load_Lag_1",
    "Load_Lag_3",
    "Load_Lag_7",
    "Intake_Lag_1",
    "Rolling_7_Load",
    "Day_of_Week",
]

TARGET = "Target_Next_Day_Backlog"


@st.cache_data(show_spinner="Loading healthcare dataset...")
def load_data():
    """Load the cleaned dataset and engineer the lag features used in training."""
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return engineer_features(df)


def engineer_features(df):
    df = df.copy()
    df["Load_Lag_1"] = df["Total System Load"].shift(1)
    df["Load_Lag_3"] = df["Total System Load"].shift(3)
    df["Load_Lag_7"] = df["Total System Load"].shift(7)
    df["Intake_Lag_1"] = df["Net Daily Intake"].shift(1)
    df["Rolling_7_Load"] = df["Total System Load"].shift(1).rolling(window=7).mean()
    df["Day_of_Week"] = df["Date"].dt.dayofweek
    return df


@st.cache_resource(show_spinner="Loading ML models...")
def load_models():
    rf = joblib.load(RF_MODEL_FILE)
    xgb = joblib.load(XGB_MODEL_FILE)
    return {
        "XGBoost (Advanced)": xgb,
        "Random Forest (Baseline)": rf,
    }


def filter_by_date(df, date_range):
    """Return rows within the inclusive date range (list/tuple of two dates)."""
    if not date_range or len(date_range) != 2:
        return df.copy()
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    return df[(df["Date"] >= start) & (df["Date"] <= end)].copy()


def model_frame(df):
    """Create the next-day backlog target and return (model_df, X, y).

    Target: will tomorrow show a backlog? (Net Daily Intake > 0 on the next day).
    """
    df = df.copy()
    df[TARGET] = (df["Net Daily Intake"] > 0).shift(-1).astype("Int64")
    model_df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    X = model_df[FEATURES]
    y = model_df[TARGET].astype(int)
    return model_df, X, y


def chronological_test_split(X, y, test_size=0.2):
    """Chronological train/test split: older data trains, recent data tests."""
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[split_idx:], y.iloc[split_idx:]
