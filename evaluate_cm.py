import os
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

os.makedirs("images", exist_ok=True)

# 1. Load data & recreate exact lag features
df = pd.read_csv('cleaned_care_load_data.csv')
df.columns = df.columns.str.strip()
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

df['Load_Lag_1'] = df['Total System Load'].shift(1)
df['Load_Lag_3'] = df['Total System Load'].shift(3)
df['Load_Lag_7'] = df['Total System Load'].shift(7)
df['Intake_Lag_1'] = df['Net Daily Intake'].shift(1)
df['Rolling_7_Load'] = df['Total System Load'].shift(1).rolling(window=7).mean()
df['Day_of_Week'] = df['Date'].dt.dayofweek
df['Target_Next_Day_Backlog'] = df['Backlog Indicator'].shift(-1)

model_df = df.dropna().reset_index(drop=True)

features = [
    'Total System Load', 'Children in CBP custody', 'Children in HHS Care',
    'Net Daily Intake', 'Load_Lag_1', 'Load_Lag_3', 'Load_Lag_7',
    'Intake_Lag_1', 'Rolling_7_Load', 'Day_of_Week'
]

X = model_df[features]
y = model_df['Target_Next_Day_Backlog'].astype(int)

# 2. Match exact 80/20 chronological test split
split_idx = int(len(model_df) * 0.8)
X_test, y_test = X.iloc[split_idx:], y.iloc[split_idx:]

# 3. Generate & save Random Forest Confusion Matrix
rf_model = joblib.load('random_forest_backlog_model.pkl')
cm_rf = confusion_matrix(y_test, rf_model.predict(X_test))
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=["Net Relief (0)", "Backlog (1)"])
disp_rf.plot(cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.savefig("images/rf_confusion_matrix.png", bbox_inches="tight", dpi=150)
plt.close()

# 4. Generate & save XGBoost Confusion Matrix
xgb_model = joblib.load('xgboost_backlog_model.pkl')
cm_xgb = confusion_matrix(y_test, xgb_model.predict(X_test))
disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_xgb, display_labels=["Net Relief (0)", "Backlog (1)"])
disp_xgb.plot(cmap="Greens")
plt.title("XGBoost Confusion Matrix")
plt.savefig("images/xgb_confusion_matrix.png", bbox_inches="tight", dpi=150)
plt.close()

print("Saved both confusion matrices inside 'images/'.")