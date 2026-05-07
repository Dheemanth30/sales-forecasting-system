"""
data_loader.py
--------------
Loads the raw Excel dataset and performs initial validation.
"""

import pandas as pd
import os


DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "raw",
    "sales.xlsx"
)


def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load raw Excel file and return a clean base DataFrame."""
    df = pd.read_excel(path)

    # Parse dates robustly
    df["Date"] = pd.to_datetime(df["Date"])

    # Standardize column names
    df.columns = [c.strip().lower() for c in df.columns]
    # Rename so downstream code always uses same names
    df = df.rename(columns={"total": "sales", "category": "category"})

    print(f"[DataLoader] Loaded {len(df):,} rows | "
          f"{df['state'].nunique()} states | "
          f"{df['date'].min().date()} → {df['date'].max().date()}")

    return df


def get_states(df: pd.DataFrame) -> list:
    """Return sorted list of unique states."""
    return sorted(df["state"].unique().tolist())


def get_state_data(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Filter DataFrame for a single state."""
    state_df = df[df["state"] == state].copy()
    if state_df.empty:
        raise ValueError(f"State '{state}' not found in dataset.")
    return state_df
