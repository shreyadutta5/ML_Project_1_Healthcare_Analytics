import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load cleaned dataset
df = pd.read_csv('cleaned_care_load_data.csv')
df.columns = df.columns.str.strip()
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# 2. Feature Engineering (Lag features & Rolling averages to prevent data leakage)
df['Load_Lag_1'] = df['Total System Load'].shift(1)
df['Load_Lag_3'] = df['Total System Load'].shift(3)
df['Load_Lag_7'] = df['Total System Load'].shift(7)

df['Intake_Lag_1'] = df['Net Daily Intake'].shift(1)
df['Rolling_7_Load'] = df['Total System Load'].shift(1).rolling(window=7).mean()
df['Day_of_Week'] = df['Date'].dt.dayofweek

# 3. Target Variable: Predict whether TOMORROW will experience a backlog (Backlog_Indicator shifted by -1)
df['Target_Next_Day_Backlog'] = df['Backlog Indicator'].shift(-1)

# Drop rows with NaN values caused by shifting/rolling
model_df = df.dropna().reset_index(drop=True)

features = [
    'Total System Load',
    'Children in CBP custody',
    'Children in HHS Care',
    'Net Daily Intake',
    'Load_Lag_1',
    'Load_Lag_3',
    'Load_Lag_7',
    'Intake_Lag_1',
    'Rolling_7_Load',
    'Day_of_Week'
]

X = model_df[features]
y = model_df['Target_Next_Day_Backlog'].astype(int)

# 4. Chronological Train-Test Split (80% past data for training, 20% recent data for testing)
split_idx = int(len(model_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}\n")

# 5. Train & Evaluate Random Forest (Primary Model)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("--- Random Forest Results ---")
print(f"Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
print("Classification Report:\n", classification_report(y_test, rf_preds))

# Feature Importance Breakdown
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print("--- Top Predictive Features (Random Forest) ---")
print(importances)

# 6. Benchmark Against Logistic Regression & XGBoost
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))

xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_acc = accuracy_score(y_test, xgb_model.predict(X_test))

print("\n--- Model Comparison Summary ---")
print(f"Logistic Regression Accuracy : {lr_acc:.4f}")
print(f"Random Forest Accuracy       : {accuracy_score(y_test, rf_preds):.4f}")
print(f"XGBoost Accuracy             : {xgb_acc:.4f}")

# 7. Save the trained Random Forest model for Streamlit integration
joblib.dump(rf_model, 'random_forest_backlog_model.pkl')
print("\nSaved trained model as 'random_forest_backlog_model.pkl'.")

# Save XGBoost alongside Random Forest
joblib.dump(xgb_model, 'xgboost_backlog_model.pkl')
print("Saved trained XGBoost model as 'xgboost_backlog_model.pkl'.")