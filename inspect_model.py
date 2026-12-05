import joblib
import pandas as pd

# Load the saved Random Forest model
model = joblib.load('random_forest_backlog_model.pkl')

print("Model Type:", type(model))
print("Number of Trees:", model.n_estimators)
print("Max Depth:", model.max_depth)
print("Expected Features:", list(model.feature_names_in_))

# View Feature Importances
importances = pd.Series(model.feature_importances_, index=model.feature_names_in_).sort_values(ascending=False)
print("\n--- Feature Importances ---")
print(importances)