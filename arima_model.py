"""
arima_model.py
--------------
SARIMA model with automatic order selection via AIC grid search.
Handles seasonality (weekly data → seasonal period = 52).
"""

import warnings
import itertools
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import joblib
import os

warnings.filterwarnings("ignore")


def auto_select_sarima_order(series: pd.Series,
                              p_range=(0, 2),
                              d_range=(0, 1),
                              q_range=(0, 2),
                              seasonal_period: int = 52) -> tuple:
    """
    Grid search over (p,d,q)(P,D,Q,s) to find best AIC.
    Simplified seasonal grid to keep runtime manageable.
    """
    best_aic = np.inf
    best_order = (1, 1, 1)
    best_seasonal = (1, 1, 0, seasonal_period)

    p_vals = range(*p_range, 1)
    d_vals = range(*d_range, 1)
    q_vals = range(*q_range, 1)

    for p, d, q in itertools.product(p_vals, d_vals, q_vals):
        for P, D, Q in [(0, 1, 0), (1, 0, 0), (1, 1, 0)]:
            try:
                model = SARIMAX(
                    series,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, seasonal_period),
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                result = model.fit(disp=False, maxiter=50)
                if result.aic < best_aic:
                    best_aic = result.aic
                    best_order = (p, d, q)
                    best_seasonal = (P, D, Q, seasonal_period)
            except Exception:
                continue

    return best_order, best_seasonal


class SARIMAForecaster:
    """
    Wrapper around statsmodels SARIMAX.
    Supports fit, predict, save, and load.
    """

    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 0, 52)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model_result = None
        self.train_series = None

    def fit(self, series: pd.Series, auto_select: bool = True) -> None:
        """
        Fit SARIMA on a weekly sales series.
        If auto_select=True, runs lightweight grid search first.
        """
        self.train_series = series.copy()

        if auto_select:
            print("    [SARIMA] Running order selection (this may take ~30s)...")
            self.order, self.seasonal_order = auto_select_sarima_order(
                series, p_range=(0, 2), d_range=(0, 2), q_range=(0, 2)
            )
            print(f"    [SARIMA] Best order: {self.order} × {self.seasonal_order}")

        model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        self.model_result = model.fit(disp=False, maxiter=200)

    def predict(self, steps: int = 8) -> np.ndarray:
        """Generate `steps` week-ahead forecasts."""
        if self.model_result is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        forecast = self.model_result.forecast(steps=steps)
        return np.maximum(forecast.values, 0)   # sales can't be negative

    def predict_in_sample(self, start: int, end: int) -> np.ndarray:
        """Predict on the training range for evaluation."""
        pred = self.model_result.predict(start=start, end=end)
        return np.maximum(pred.values, 0)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"order": self.order,
                     "seasonal_order": self.seasonal_order,
                     "model_result": self.model_result,
                     "train_series": self.train_series}, path)

    @classmethod
    def load(cls, path: str) -> "SARIMAForecaster":
        data = joblib.load(path)
        obj = cls(order=data["order"], seasonal_order=data["seasonal_order"])
        obj.model_result = data["model_result"]
        obj.train_series = data["train_series"]
        return obj
