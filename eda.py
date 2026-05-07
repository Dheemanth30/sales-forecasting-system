import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_excel("data/raw/sales.xlsx")

# Convert date column
df['Date'] = pd.to_datetime(df['Date'])

# Sort by date
df = df.sort_values(by='Date')

# Show first rows
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumns:")
print(df.columns)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Date range
print("\nDate Range:")
print(df['Date'].min())
print(df['Date'].max())

# Overall sales trend
daily_sales = df.groupby('Date')['Total'].sum()

plt.figure(figsize=(12,5))
plt.plot(daily_sales)

plt.title("Overall Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)
plt.show()