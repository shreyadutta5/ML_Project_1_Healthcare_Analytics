import pandas as pd

# 1. Load the dataset (Update this filename if yours is slightly different)
file_path = 'HHS_Unaccompanied_Alien_Children_Program.csv'
df = pd.read_csv(file_path)

print("--- Initial Data Overview ---")
print(df.info())

# 2. Clean Numeric Columns (Fixes TypeError from commas or text formatting)
numeric_cols = [
    'Children apprehended and placed in CBP custody',
    'Children in CBP custody',
    'Children transferred out of CBP custody',
    'Children in HHS Care',
    'Children discharged from HHS Care'
]

for col in numeric_cols:
    if col in df.columns:
        # Remove commas/spaces and convert safely to numbers
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '').str.strip(), errors='coerce')

# 3. Structure the Timeline
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)

# Check for missing or duplicated dates
duplicate_dates = df['Date'].duplicated().sum()
full_date_range = pd.date_range(start=df['Date'].min(), end=df['Date'].max(), freq='D')
missing_dates = full_date_range.difference(df['Date'])

print(f"\n--- Timeline Validation ---")
print(f"Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"Duplicate Dates: {duplicate_dates}")
print(f"Missing Dates: {len(missing_dates)}")

# 4. Logical Constraint Validations
cbp_anomalies = df[df['Children transferred out of CBP custody'] > df['Children in CBP custody']]
hhs_anomalies = df[df['Children discharged from HHS Care'] > df['Children in HHS Care']]

print(f"\n--- Logical Constraints ---")
print(f"CBP Transfer > Custody anomalies: {len(cbp_anomalies)}")
print(f"HHS Discharge > Care anomalies: {len(hhs_anomalies)}")

# 5. Derived Healthcare Capacity Metrics
df['Total System Load'] = df['Children in CBP custody'] + df['Children in HHS Care']
df['Net Daily Intake'] = df['Children transferred out of CBP custody'] - df['Children discharged from HHS Care']
df['Care Load Growth Rate (%)'] = df['Total System Load'].pct_change() * 100
df['Backlog Indicator'] = (df['Net Daily Intake'] > 0).astype(int)

# 6. Save Cleaned Dataset
df.to_csv('cleaned_care_load_data.csv', index=False)
print("\nSuccess! Cleaned data saved to 'cleaned_care_load_data.csv'.")