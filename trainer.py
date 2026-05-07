"""
trainer.py - Fixed version (saves only best model)
"""

import os
import json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from src.data_loader import load_raw_data, get_states, get_state_data
from src.preprocessor import preprocess_state
from src.feature_engineer import (
    engineer_features, get_feature_columns,
    train_val_split
)
from src.models.arima_model import SARIMAForecaster
from src.models.prophet_model import ProphetForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.models.lstm_model import LSTMForecaster
from src.evaluator import evaluate_all, select_best_model, summarize_results

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")
VAL_WEEKS = 16


def train_state(state, raw_df, skip_lstm=False):
    print(f"\n{'='*60}")
    print(f"  Training models for: {state}")
    print(f"{'='*60}")

    state_raw = get_state_data(raw_df, state)
    weekly_df = preprocess_state(state_raw)
    feat_df = engineer_features(weekly_df)
    feature_cols = get_feature_columns()
    train_df, val_df = train_val_split(feat_df, val_weeks=VAL_WEEKS)
    print(f"  Train: {len(train_df)} weeks | Val: {len(val_df)} weeks")

    print("  [1/4] Fitting SARIMA...")
    sarima = None
    train_series = train_df.set_index("date")["sales"]
    try:
        sarima = SARIMAForecaster()
        sarima.fit(train_series, auto_select=True)
        sarima_val_preds = sarima.predict_in_sample(
            start=len(train_series) - VAL_WEEKS,
            end=len(train_series) - 1
        )
    except Exception as e:
        print(f"    [SARIMA] Failed: {e}. Using fallback.")
        sarima_val_preds = train_series.values[-VAL_WEEKS:]
        sarima = None

    print("  [2/4] Fitting Prophet...")
    prophet = ProphetForecaster()
    prophet_series = train_df.set_index("date")["sales"]
    prophet.fit(prophet_series)
    prophet.predict(steps=8)
    prophet_val_preds = prophet.predict_in_sample(n_val=VAL_WEEKS)

    print("  [3/4] Fitting XGBoost...")
    xgb = XGBoostForecaster()
    xgb.fit(train_df, val_df, feature_cols=feature_cols)
    xgb_val_preds = xgb.predict_val(val_df)

    lstm = None
    lstm_val_preds = None
    if not skip_lstm:
        print("  [4/4] Fitting LSTM...")
        lstm = LSTMForecaster(lookback=12, epochs=80)
        lstm.fit(train_df, val_df, feature_cols=feature_cols)
        lstm_val_preds = lstm.predict_val(train_df, val_df)
    else:
        print("  [4/4] LSTM skipped.")

    val_actuals = val_df.dropna(subset=feature_cols)["sales"].values
    predictions = {
        "SARIMA": sarima_val_preds[-len(val_actuals):],
        "Prophet": prophet_val_preds[-len(val_actuals):],
        "XGBoost": xgb_val_preds[-len(val_actuals):],
    }
    if lstm_val_preds is not None:
        predictions["LSTM"] = lstm_val_preds[-len(val_actuals):]

    results_df = evaluate_all(predictions, val_actuals)
    best_model = select_best_model(results_df)
    summarize_results(state, results_df, best_model)

    print(f"  Saving best model: {best_model}")
    state_dir = os.path.join(MODELS_DIR, state)
    os.makedirs(state_dir, exist_ok=True)

    model_map = {
        "SARIMA": (sarima, "sarima.pkl"),
        "Prophet": (prophet, "prophet.pkl"),
        "XGBoost": (xgb, "xgboost.pkl"),
    }
    if lstm is not None:
        model_map["LSTM"] = (lstm, "lstm.pkl")

    best_obj, best_filename = model_map[best_model]
    if best_obj is not None:
        best_obj.save(os.path.join(state_dir, best_filename))

    return {
        "state": state,
        "best_model": best_model,
        "metrics": results_df.set_index("model").to_dict(orient="index"),
        "train_weeks": len(train_df),
        "val_weeks": len(val_df),
        "last_training_date": str(train_df["date"].max().date()),
    }


def train_all_states(states=None, skip_lstm=False, limit=None):
    raw_df = load_raw_data()
    all_states = get_states(raw_df)

    if states:
        all_states = [s for s in all_states if s in states]
    if limit:
        all_states = all_states[:limit]

    os.makedirs(MODELS_DIR, exist_ok=True)
    all_metadata = {}
    failed_states = []

    for state in all_states:
        try:
            state_meta = train_state(state, raw_df, skip_lstm=skip_lstm)
            all_metadata[state] = state_meta
        except Exception as e:
            print(f"  Failed for {state}: {e}")
            failed_states.append(state)

    with open(METADATA_PATH, "w") as f:
        json.dump(all_metadata, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Trained: {len(all_metadata)} states")
    if failed_states:
        print(f"  Failed: {failed_states}")
    print(f"  Metadata saved to: {METADATA_PATH}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    train_all_states(skip_lstm=True)