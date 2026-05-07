"""
evaluator.py
------------
Computes MAE, RMSE, MAPE for each model on the validation set.
Auto-selects the best model per state based on lowest RMSE.
"""

import numpy as np
import pandas as pd
from typing import Dict


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error. Avoids division by zero with eps."""
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def evaluate_all(predictions: Dict[str, np.ndarray],
                 actuals: np.ndarray) -> pd.DataFrame:
    """
    Args:
        predictions: dict of {model_name: np.ndarray of val predictions}
        actuals: array of actual validation values

    Returns:
        DataFrame with columns [model, MAE, RMSE, MAPE] sorted by RMSE.
    """
    rows = []
    for model_name, preds in predictions.items():
        # Align lengths (SARIMA / LSTM may produce slightly different val lengths)
        min_len = min(len(preds), len(actuals))
        p = preds[-min_len:]
        a = actuals[-min_len:]
        rows.append({
            "model": model_name,
            "MAE": round(mae(a, p), 2),
            "RMSE": round(rmse(a, p), 2),
            "MAPE": round(mape(a, p), 4),
        })
    results_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return results_df


def select_best_model(results_df: pd.DataFrame) -> str:
    """Return the model name with the lowest RMSE."""
    return results_df.iloc[0]["model"]


def summarize_results(state: str, results_df: pd.DataFrame,
                      best_model: str) -> None:
    """Pretty print evaluation results for a state."""
    print(f"\n  {'='*52}")
    print(f"  📊 Evaluation Results — {state}")
    print(f"  {'='*52}")
    for _, row in results_df.iterrows():
        marker = " ✅ BEST" if row["model"] == best_model else ""
        print(f"  {row['model']:<12} | MAE: {row['MAE']:>14,.0f} | "
              f"RMSE: {row['RMSE']:>14,.0f} | MAPE: {row['MAPE']:>6.2f}%{marker}")
    print(f"  {'='*52}\n")
