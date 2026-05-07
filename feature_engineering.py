import pandas as pd

# Load dataset
df = pd.read_excel("data/raw/sales.xlsx")

# Convert date column
df['Date'] = pd.to_datetime(df['Date'])

# Sort data
df = df.sort_values(by='Date')

# =========================
# Lag Features
# =========================

df['lag_1'] = df['Total'].shift(1)
df['lag_7'] = df['Total'].shift(7)
df['lag_30'] = df['Total'].shift(30)

# =========================
# Rolling Features
# =========================

df['rolling_mean_7'] = df['Total'].rolling(window=7).mean()

df['rolling_std_7'] = df['Total'].rolling(window=7).std()

# =========================
# Date Features
# =========================

df['day_of_week'] = df['Date'].dt.dayofweek

df['month'] = df['Date'].dt.month

df['year'] = df['Date'].dt.year

# =========================
# Remove Null Rows
# =========================

df = df.dropna()

# =========================
# Save Processed Dataset
# =========================

df.to_csv("data/processed_sales.csv", index=False)

print(df.head())

print("\nFeature Engineering Completed!")