"""Model Comparison & Evaluation — Random Forest vs. XGBoost on the test split."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from components.charts import importance_chart
from utils.data_loader import (
    FEATURES,
    IMAGES_DIR,
    chronological_test_split,
    load_data,
    load_models,
    model_frame,
)

st.title("⚖️ Model Comparison & Evaluation")
st.markdown(
    "Side-by-side evaluation of the Random Forest baseline and XGBoost models on "
    "the chronological test set (most recent 20% of data), trained to predict "
    "next-day backlog growth."
)

df = load_data()
models = load_models()

_, X, y = model_frame(df)
X_test, y_test = chronological_test_split(X, y)

# -----------------------------------------------------------------------------
# Test-set metrics
# -----------------------------------------------------------------------------
st.subheader("Test-Set Performance Metrics")
metric_rows = []
for name, model in models.items():
    preds = model.predict(X_test)
    metric_rows.append(
        {
            "Model": name,
            "Accuracy": f"{accuracy_score(y_test, preds) * 100:.1f}%",
            "Precision": f"{precision_score(y_test, preds, zero_division=0) * 100:.1f}%",
            "Recall": f"{recall_score(y_test, preds, zero_division=0) * 100:.1f}%",
            "F1 Score": f"{f1_score(y_test, preds, zero_division=0) * 100:.1f}%",
        }
    )
st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

st.caption(
    "Chronological 80/20 split: models train on the older 80% of records and are "
    "evaluated on the most recent 20%, mimicking real-world deployment."
)

# -----------------------------------------------------------------------------
# Confusion matrices
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Confusion Matrices (Test Set)")
cm_left, cm_right = st.columns(2)
with cm_left:
    st.subheader("Random Forest")
    st.image(str(IMAGES_DIR / "rf_confusion_matrix.png"), use_container_width=True)
with cm_right:
    st.subheader("XGBoost")
    st.image(str(IMAGES_DIR / "xgb_confusion_matrix.png"), use_container_width=True)

# -----------------------------------------------------------------------------
# Feature importance, side by side
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Feature Importance Comparison")
imp_left, imp_right = st.columns(2)
with imp_left:
    st.plotly_chart(
        importance_chart(models["Random Forest (Baseline)"], FEATURES),
        use_container_width=True,
    )
with imp_right:
    st.plotly_chart(
        importance_chart(models["XGBoost (Advanced)"], FEATURES),
        use_container_width=True,
    )
