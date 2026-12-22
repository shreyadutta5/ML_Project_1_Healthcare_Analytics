"""Historical Data Explorer — filterable table and CSV export."""

import streamlit as st

from utils.data_loader import filter_by_date, load_data

st.title("📄 Historical Data Explorer")
st.markdown(
    "Browse the cleaned daily operational records for the central healthcare "
    "system. Use the sidebar date filter to narrow the window, then download "
    "the filtered data as CSV."
)

df = load_data()

st.sidebar.header("🔎 Filter Timeline")
min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Select Date Range",
    [min_date, max_date],
    min_value=min_date,
    max_value=max_date,
    key="date_range",
)
filtered_df = filter_by_date(df, date_range)

st.subheader(f"Records: {len(filtered_df):,}")

display_df = filtered_df.sort_values("Date", ascending=False).copy()
display_df["Date"] = display_df["Date"].dt.date
st.dataframe(display_df, use_container_width=True, hide_index=True)

st.divider()
csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Filtered Data as CSV",
    data=csv_bytes,
    file_name="filtered_care_load_data.csv",
    mime="text/csv",
    use_container_width=True,
)
