"""Prediction & Simulation Log — history of what-if simulations run in the app."""

import pandas as pd
import streamlit as st

st.title("📒 Prediction & Simulation Log")
st.markdown(
    "History of what-if capacity simulations saved from the Next-Day Backlog "
    "Forecast page. Logs live in the current browser session and are cleared "
    "when you close or refresh the tab."
)

log = st.session_state.get("prediction_log", [])

if not log:
    st.info("No simulations logged yet. Run a what-if simulation on the "
            "**Next-Day Backlog Forecast** page and click **Save this simulation "
            "to the Prediction Log**.")
else:
    log_df = pd.DataFrame(log)
    st.subheader(f"Logged Simulations: {len(log_df)}")
    st.dataframe(log_df.iloc[::-1], use_container_width=True, hide_index=True)

    csv_bytes = log_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Prediction Log as CSV",
        data=csv_bytes,
        file_name="prediction_log.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if st.button("🗑️ Clear Log", use_container_width=True):
        st.session_state.prediction_log = []
        st.rerun()
