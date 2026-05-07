"""
forecaster.py
-------------
Loads the best trained model for a given state and generates
8-week-ahead forecasts with confidence intervals.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import timedelta
from typing import Optional

from src.data_loader import load_raw_data, get_state_data
from src.preprocessor import preprocess_state
from src.feature_engineer import engineer_features, get_feature_columns

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")


def load_metadata() -> dict:
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            "metadata.json not found. Run trainer.py first.")
    with open(METADATA_PATH) as f:
        return json.load(f)


def get_best_model_name(state: str) -> str:
    meta = load_metadata()
    if state not in meta:
        raise ValueError(f"State '{state}' not found in metadata. "
                         f"Was it trained?")
    return meta[state]["best_model"]


def load_model(state: str, model_name: str):
    """Load the serialized model for a given state and model name."""
    model_path = os.path.join(MODELS_DIR, state, f"{model_name.lower()}.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if model_name == "SARIMA":
        from src.models.arima_model import SARIMAForecaster
        return SARIMAForecaster.load(model_path)
    elif model_name == "Prophet":
        from src.models.prophet_model import ProphetForecaster
        return ProphetForecaster.load(model_path)
    elif model_name == "XGBoost":
        from src.models.xgboost_model import XGBoostForecaster
        return XGBoostForecaster.load(model_path)
    elif model_name == "LSTM":
        from src.models.lstm_model import LSTMForecaster
        return LSTMForecaster.load(model_path)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def generate_forecast_dates(last_date: pd.Timestamp,
                             steps: int = 8) -> list:
    """Generate weekly forecast dates starting from last_date + 1 week."""
    return [
        (last_date + timedelta(weeks=i + 1)).strftime("%Y-%m-%d")
        for i in range(steps)
    ]


def forecast_state(state: str,
                   steps: int = 8,
                   model_override: Optional[str] = None) -> dict:
    """
    Generate 8-week forecast for a given state.

    Args:
        state: State name (e.g., "California").
        steps: Number of weeks to forecast (default 8).
        model_override: Force a specific model (None = use best).

    Returns:
        dict with forecast details.
    """
    # Load raw data to get last date
    raw_df = load_raw_data()
    state_raw = get_state_data(raw_df, state)
    weekly_df = preprocess_state(state_raw)
    last_date = weekly_df["date"].max()

    # Determine model
    model_name = model_override or get_best_model_name(state)
    model = load_model(state, model_name)

    # Generate forecasts
    if model_name == "Prophet":
        fc_df = model.get_forecast_with_ci(steps=steps)
        forecasts = fc_df["forecast"].values.tolist()
        lower_ci = fc_df["lower_ci"].values.tolist()
        upper_ci = fc_df["upper_ci"].values.tolist()
    else:
        forecasts = model.predict(steps=steps).tolist()
        # Simple ±15% CI for non-Prophet models
        lower_ci = [f * 0.85 for f in forecasts]
        upper_ci = [f * 1.15 for f in forecasts]

    dates = generate_forecast_dates(last_date, steps)

    # Load metadata for metrics
    meta = load_metadata()
    state_meta = meta.get(state, {})
    model_metrics = state_meta.get("metrics", {}).get(model_name, {})

    return {
        "state": state,
        "model_used": model_name,
        "forecast_horizon_weeks": steps,
        "last_training_date": state_meta.get("last_training_date"),
        "model_metrics": model_metrics,
        "forecast": [
            {
                "week": i + 1,
                "date": dates[i],
                "sales_forecast": round(forecasts[i], 2),
                "lower_ci": round(lower_ci[i], 2),
                "upper_ci": round(upper_ci[i], 2),
            }
            for i in range(steps)
        ],
    }


def forecast_all_states(steps: int = 8) -> dict:
    """Generate forecasts for all trained states."""
    meta = load_metadata()
    results = {}
    for state in meta.keys():
        try:
            results[state] = forecast_state(state, steps=steps)
        except Exception as e:
            results[state] = {"error": str(e)}
    return results
