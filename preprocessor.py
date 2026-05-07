"""
preprocessor.py
---------------
Handles:
  - Irregular date resampling → weekly (Sunday week-end)
  - Missing value imputation (forward fill + linear interpolation)
  - Outlier detection (IQR-based capping)
"""

import pandas as pd
import numpy as np


def resample_to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a state-level DataFrame with irregular dates and resamples to
    weekly frequency (week ending Sunday 'W-SUN').

    Strategy: sum sales within each week (in case multiple entries fall
    in the same week), then forward-fill any resulting gaps.
    """
    df = df.copy()
    df = df.set_index("date").sort_index()

    # Keep only the sales column for resampling
    weekly = df["sales"].resample("W").sum()

    # Replace zeros that came from empty weeks with NaN, then interpolate
    weekly = weekly.replace(0, np.nan)

    # Linear interpolation for short gaps, then forward/back fill edges
    weekly = weekly.interpolate(method="linear", limit=4)
    weekly = weekly.ffill().bfill()

    weekly_df = weekly.reset_index()
    weekly_df.columns = ["date", "sales"]
    weekly_df["state"] = df["state"].iloc[0]

    return weekly_df


def add_missing_date_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a boolean column 'was_missing' = True for dates that were
    originally missing and had to be imputed during resampling.
    (Useful for model transparency.)
    """
    df = df.copy()
    # A simple heuristic: mark rows where sales value is identical to
    # the immediately preceding value (strong sign of forward-fill)
    df["was_imputed"] = (df["sales"].diff() == 0)
    return df


def cap_outliers(df: pd.DataFrame, col: str = "sales", factor: float = 3.0) -> pd.DataFrame:
    """
    IQR-based capping: values beyond median ± factor * IQR are capped.
    Prevents extreme spikes from distorting model training.
    """
    df = df.copy()
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR
    original_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower=lower, upper=upper)
    if original_outliers > 0:
        print(f"  [Preprocessor] Capped {original_outliers} outliers in '{col}'")
    return df


def preprocess_state(state_df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline for a single state:
    1. Resample to weekly
    2. Cap outliers
    3. Add imputation flag
    """
    weekly = resample_to_weekly(state_df)
    weekly = cap_outliers(weekly, col="sales")
    weekly = add_missing_date_flags(weekly)
    weekly = weekly.sort_values("date").reset_index(drop=True)
    return weekly


def preprocess_all_states(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply preprocessing to all states and return combined DataFrame.
    """
    states = raw_df["state"].unique()
    processed_parts = []

    for state in states:
        state_df = raw_df[raw_df["state"] == state].copy()
        processed = preprocess_state(state_df)
        processed_parts.append(processed)

    combined = pd.concat(processed_parts, ignore_index=True)
    print(f"[Preprocessor] Done. {len(combined):,} weekly rows across {len(states)} states.")
    return combined
