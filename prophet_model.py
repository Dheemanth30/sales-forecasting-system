"""
prophet_model.py
----------------
Facebook Prophet wrapper for weekly sales forecasting.
Prophet natively handles:
  - Trend changes
  - Weekly & yearly seasonality
  - Holiday effects
"""

import pandas as pd
import numpy as np
from prophet import Prophet
import holidays
import joblib
import os
import logging

# Suppress Prophet's verbose stdout
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def build_us_holidays_df(years: list) -> pd.DataFrame:
    """Build a holiday DataFrame in Prophet's required format."""
    us_holidays = holidays.US(years=years)
    records = []
    for date, name in us_holidays.items():
        records.append({
            "holiday": name,
            "ds": pd.Timestamp(date),
            "lower_window": -1,    # effect starts 1 day before
            "upper_window": 1,     # effect lasts 1 day after
        })
    return pd.DataFrame(records)


class ProphetForecaster:
    """
    Prophet wrapper that:
    - Reformats data to Prophet's ds/y convention
    - Adds US holidays
    - Adds weekly + yearly seasonality
    - Generates future forecast DataFrame
    """

    def __init__(self,
                 yearly_seasonality: bool = True,
                 weekly_seasonality: bool = False,    # data is already weekly
                 changepoint_prior_scale: float = 0.15,
                 seasonality_prior_scale: float = 10.0):
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.model = None
        self.forecast_df = None

    def _build_prophet_df(self, series: pd.Series) -> pd.DataFrame:
        """Convert (date-indexed) Series to Prophet's ds/y format."""
        df = series.reset_index()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])
        return df

    def fit(self, series: pd.Series) -> None:
        """Fit Prophet model on a weekly sales series."""
        years = list(range(series.index.min().year,
                           series.index.max().year + 3))
        holiday_df = build_us_holidays_df(years)

        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=False,
            holidays=holiday_df,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            interval_width=0.90,
        )

        prophet_df = self._build_prophet_df(series)
        self.model.fit(prophet_df)

    def predict(self, steps: int = 8) -> np.ndarray:
        """Forecast `steps` weeks into the future."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        future = self.model.make_future_dataframe(periods=steps, freq="W")
        self.forecast_df = self.model.predict(future)
        # Return only the future `steps` rows
        predictions = self.forecast_df["yhat"].values[-steps:]
        return np.maximum(predictions, 0)

    def predict_in_sample(self, n_val: int) -> np.ndarray:
        """
        Return in-sample predictions for the last n_val rows.
        Used during evaluation.
        """
        if self.forecast_df is None:
            raise RuntimeError("Call predict() first.")
        preds = self.forecast_df["yhat"].values[-(n_val + 8):-8]
        return np.maximum(preds, 0)

    def get_forecast_with_ci(self, steps: int = 8) -> pd.DataFrame:
        """Return forecast with 90% confidence interval."""
        self.predict(steps)
        future_fc = self.forecast_df.tail(steps)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        future_fc.columns = ["date", "forecast", "lower_ci", "upper_ci"]
        future_fc[["forecast", "lower_ci", "upper_ci"]] = future_fc[
            ["forecast", "lower_ci", "upper_ci"]].clip(lower=0)
        return future_fc

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "ProphetForecaster":
        return joblib.load(path)
