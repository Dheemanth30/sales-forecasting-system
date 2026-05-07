"""
feature_engineer.py
-------------------
Creates features required for ML-based models (XGBoost, LSTM):
  - Lag features: t-1, t-7, t-30 (in weeks: lag-1, lag-7, lag-30 rows)
  - Rolling statistics: mean & std over 4-week and 8-week windows
  - Calendar features: week_of_year, month, quarter, day_of_week
  - US federal holiday flag
  - Train / validation split (time-based, no leakage)
"""

import pandas as pd
import numpy as np
import holidays


US_HOLIDAYS = holidays.US()


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add date-derived features."""
    df = df.copy()
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day_of_week"] = df["date"].dt.dayofweek       # 0=Mon … 6=Sun
    df["year"] = df["date"].dt.year
    df["is_year_start"] = (df["month"] == 1).astype(int)
    df["is_year_end"] = (df["month"] == 12).astype(int)
    return df


def add_holiday_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a binary 'is_holiday_week' flag = 1 if the week contains a
    US federal holiday (checks all 7 days of the week ending on 'date').
    """
    df = df.copy()

    def week_has_holiday(week_end_date):
        week_start = week_end_date - pd.Timedelta(days=6)
        for day_offset in range(7):
            check_date = (week_start + pd.Timedelta(days=day_offset)).date()
            if check_date in US_HOLIDAYS:
                return 1
        return 0

    df["is_holiday_week"] = df["date"].apply(week_has_holiday)
    return df


def add_lag_features(df: pd.DataFrame, lags: list = [1, 7, 30]) -> pd.DataFrame:
    """
    Add lag features on the 'sales' column.
    Note: data is weekly, so lag-7 = 7 rows back ≈ 7 weeks ago,
          lag-30 = 30 rows ≈ 30 weeks ago.
    These map to the spirit of t-7 and t-30 in a weekly dataset.
    """
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df["sales"].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame,
                          windows: list = [4, 8]) -> pd.DataFrame:
    """
    Add rolling mean and std over specified week windows.
    min_periods=1 prevents NaN for the very start of the series.
    """
    df = df.copy()
    for w in windows:
        df[f"rolling_mean_{w}w"] = (
            df["sales"].shift(1).rolling(window=w, min_periods=1).mean()
        )
        df[f"rolling_std_{w}w"] = (
            df["sales"].shift(1).rolling(window=w, min_periods=1).std().fillna(0)
        )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline for a single state DataFrame.
    Run AFTER preprocessing (weekly resampled data).
    """
    df = add_calendar_features(df)
    df = add_holiday_flag(df)
    df = add_lag_features(df, lags=[1, 7, 30])
    df = add_rolling_features(df, windows=[4, 8])
    return df


def get_feature_columns() -> list:
    """Return the list of ML feature column names (no target, no date)."""
    return [
        "week_of_year", "month", "quarter", "day_of_week",
        "year", "is_year_start", "is_year_end", "is_holiday_week",
        "lag_1", "lag_7", "lag_30",
        "rolling_mean_4w", "rolling_std_4w",
        "rolling_mean_8w", "rolling_std_8w",
    ]


def train_val_split(df: pd.DataFrame,
                    val_weeks: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Time-series-safe train/validation split.
    The last `val_weeks` rows form the validation set.
    No shuffling. No data leakage.

    Args:
        df: Feature-engineered DataFrame sorted by date.
        val_weeks: How many weeks to hold out for validation (default 16 = ~4 months).

    Returns:
        (train_df, val_df)
    """
    df = df.sort_values("date").reset_index(drop=True)
    split_idx = len(df) - val_weeks
    train = df.iloc[:split_idx].copy()
    val = df.iloc[split_idx:].copy()
    return train, val


def prepare_xy(df: pd.DataFrame,
               feature_cols: list = None,
               target_col: str = "sales") -> tuple:
    """
    Drop NaN rows (from lags) and return X, y arrays.
    """
    if feature_cols is None:
        feature_cols = get_feature_columns()
    df_clean = df.dropna(subset=feature_cols + [target_col]).copy()
    X = df_clean[feature_cols].values
    y = df_clean[target_col].values
    return X, y, df_clean
