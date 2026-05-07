"""
xgboost_model.py
----------------
XGBoost-based sales forecaster using engineered lag + calendar features.
Uses recursive (multi-step) prediction for the 8-week horizon.
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os


class XGBoostForecaster:
    """
    XGBoost forecaster with:
    - Lag + calendar features as input
    - StandardScaler normalization
    - Recursive multi-step prediction for 8-week horizon
    """

    def __init__(self,
                 n_estimators: int = 500,
                 max_depth: int = 5,
                 learning_rate: float = 0.05,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 random_state: int = 42):
        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            verbosity=0,
            objective="reg:squarederror",
            early_stopping_rounds=50,
        )
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.last_known = None    # last rows of training data for recursive pred

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
            feature_cols: list, target_col: str = "sales") -> None:
        """
        Fit XGBoost with early stopping on the validation set.

        Args:
            train_df: Training DataFrame (feature-engineered, no NaN in features).
            val_df: Validation DataFrame for early stopping.
            feature_cols: List of feature column names.
            target_col: Name of the target column.
        """
        self.feature_cols = feature_cols

        train_clean = train_df.dropna(subset=feature_cols + [target_col])
        val_clean = val_df.dropna(subset=feature_cols + [target_col])

        X_train = train_clean[feature_cols].values
        y_train = train_clean[target_col].values
        X_val = val_clean[feature_cols].values
        y_val = val_clean[target_col].values

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False,
        )

        # Store last rows of training + validation for recursive forecasting
        combined = pd.concat([train_df, val_df]).sort_values("date").reset_index(drop=True)
        self.last_known = combined.tail(35).copy()   # keep enough rows for lag-30
        print(f"    [XGBoost] Best iteration: {self.model.best_iteration}")

    def predict(self, steps: int = 8) -> np.ndarray:
        """
        Recursive multi-step forecasting.
        Each step predicts one week ahead, appends the prediction
        to the history, and recomputes features for the next step.
        """
        if self.last_known is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        from src.feature_engineer import (
            add_calendar_features, add_holiday_flag,
            add_lag_features, add_rolling_features
        )

        history = self.last_known.copy()
        forecasts = []

        for _ in range(steps):
            next_date = history["date"].max() + pd.Timedelta(weeks=1)

            # Build next row stub
            new_row = pd.DataFrame({"date": [next_date], "sales": [np.nan],
                                    "state": [history["state"].iloc[0]]})
            extended = pd.concat([history, new_row], ignore_index=True)

            # Recompute features on extended history
            extended = add_calendar_features(extended)
            extended = add_holiday_flag(extended)
            extended = add_lag_features(extended, lags=[1, 7, 30])
            extended = add_rolling_features(extended, windows=[4, 8])

            # Grab last row (the stub we just added)
            next_features = extended.iloc[-1][self.feature_cols].values.reshape(1, -1)
            next_scaled = self.scaler.transform(next_features)
            pred = float(self.model.predict(next_scaled)[0])
            pred = max(pred, 0)

            # Fill prediction into history for next iteration
            extended.iloc[-1, extended.columns.get_loc("sales")] = pred
            history = extended.tail(35).reset_index(drop=True)
            forecasts.append(pred)

        return np.array(forecasts)

    def predict_val(self, val_df: pd.DataFrame) -> np.ndarray:
        """Direct (non-recursive) prediction on validation features."""
        val_clean = val_df.dropna(subset=self.feature_cols)
        X = val_clean[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)
        return np.maximum(preds, 0)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"model": self.model,
                     "scaler": self.scaler,
                     "feature_cols": self.feature_cols,
                     "last_known": self.last_known}, path)

    @classmethod
    def load(cls, path: str) -> "XGBoostForecaster":
        data = joblib.load(path)
        obj = cls()
        obj.model = data["model"]
        obj.scaler = data["scaler"]
        obj.feature_cols = data["feature_cols"]
        obj.last_known = data["last_known"]
        return obj
