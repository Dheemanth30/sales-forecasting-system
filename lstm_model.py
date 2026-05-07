"""
lstm_model.py
-------------
LSTM (Long Short-Term Memory) forecaster for weekly sales data.
Uses a sliding window of past `lookback` weeks as input.
Recursive multi-step prediction for the 8-week horizon.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# Suppress TF logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def build_lstm_model(lookback: int, n_features: int,
                     units: int = 64, dropout: float = 0.2):
    """Build a 2-layer LSTM model with dropout."""
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

    model = Sequential([
        Input(shape=(lookback, n_features)),
        LSTM(units, return_sequences=True),
        Dropout(dropout),
        LSTM(units // 2),
        Dropout(dropout),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse",
                  metrics=["mae"])
    return model


def create_sequences(X: np.ndarray, y: np.ndarray,
                     lookback: int) -> tuple:
    """
    Create (input_sequence, target) pairs for LSTM training.

    For each position t, input = X[t-lookback:t], target = y[t].
    """
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i - lookback:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


class LSTMForecaster:
    """
    LSTM forecaster wrapper:
    - MinMax-scales both features and target independently
    - Creates sliding window sequences
    - Recursive prediction for multi-step horizon
    """

    def __init__(self, lookback: int = 12, units: int = 64,
                 dropout: float = 0.2, epochs: int = 80,
                 batch_size: int = 16, patience: int = 15):
        self.lookback = lookback
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

        self.model = None
        self.feature_scaler = MinMaxScaler()
        self.target_scaler = MinMaxScaler()
        self.feature_cols = None
        self.last_sequence = None     # last `lookback` rows for recursive pred

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
            feature_cols: list, target_col: str = "sales") -> None:
        """
        Fit LSTM model.

        Args:
            train_df: Training DataFrame.
            val_df: Validation DataFrame.
            feature_cols: Feature column names.
            target_col: Target column name.
        """
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

        self.feature_cols = feature_cols

        train_clean = train_df.dropna(subset=feature_cols + [target_col])
        val_clean = val_df.dropna(subset=feature_cols + [target_col])

        X_train = train_clean[feature_cols].values
        y_train = train_clean[target_col].values.reshape(-1, 1)
        X_val = val_clean[feature_cols].values
        y_val = val_clean[target_col].values.reshape(-1, 1)

        # Scale
        X_train_s = self.feature_scaler.fit_transform(X_train)
        y_train_s = self.target_scaler.fit_transform(y_train)
        X_val_s = self.feature_scaler.transform(X_val)
        y_val_s = self.target_scaler.transform(y_val)

        # Combine for sequence creation (train only for Xs/ys)
        X_seq, y_seq = create_sequences(X_train_s, y_train_s.ravel(), self.lookback)
        X_val_seq, y_val_seq = create_sequences(
            np.vstack([X_train_s[-self.lookback:], X_val_s]),
            np.concatenate([y_train_s.ravel()[-self.lookback:], y_val_s.ravel()]),
            self.lookback
        )

        self.model = build_lstm_model(
            lookback=self.lookback,
            n_features=len(feature_cols),
            units=self.units,
            dropout=self.dropout,
        )

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=self.patience,
                          restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=7, verbose=0, min_lr=1e-6),
        ]

        self.model.fit(
            X_seq, y_seq,
            validation_data=(X_val_seq, y_val_seq),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=0,
        )

        # Save last `lookback` scaled feature rows for recursive prediction
        combined = np.vstack([X_train_s, X_val_s])
        self.last_sequence = combined[-self.lookback:].copy()
        print(f"    [LSTM] Training complete. Lookback={self.lookback}w.")

    def predict(self, steps: int = 8) -> np.ndarray:
        """
        Recursive multi-step forecasting.
        Uses only the sales lag column (lag_1) from the feature set to
        update the input sequence after each step.
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        sequence = self.last_sequence.copy()
        forecasts_scaled = []

        # Index of lag_1 in feature_cols (used to update next input)
        lag1_idx = self.feature_cols.index("lag_1") if "lag_1" in self.feature_cols else None

        for _ in range(steps):
            x_input = sequence.reshape(1, self.lookback, len(self.feature_cols))
            pred_scaled = float(self.model.predict(x_input, verbose=0)[0, 0])
            forecasts_scaled.append(pred_scaled)

            # Shift sequence and set lag_1 of next step to this prediction
            new_row = sequence[-1].copy()
            if lag1_idx is not None:
                new_row[lag1_idx] = pred_scaled
            sequence = np.vstack([sequence[1:], new_row])

        # Inverse transform
        forecasts = self.target_scaler.inverse_transform(
            np.array(forecasts_scaled).reshape(-1, 1)
        ).ravel()

        return np.maximum(forecasts, 0)

    def predict_val(self, train_df: pd.DataFrame,
                    val_df: pd.DataFrame) -> np.ndarray:
        """Non-recursive prediction on validation set sequences."""
        train_clean = train_df.dropna(subset=self.feature_cols)
        val_clean = val_df.dropna(subset=self.feature_cols)

        X_train_s = self.feature_scaler.transform(train_clean[self.feature_cols].values)
        X_val_s = self.feature_scaler.transform(val_clean[self.feature_cols].values)
        y_val = val_clean["sales"].values

        X_combined = np.vstack([X_train_s[-self.lookback:], X_val_s])
        y_combined = np.ones(self.lookback + len(X_val_s))

        X_seq, _ = create_sequences(X_combined, y_combined, self.lookback)
        preds_scaled = self.model.predict(X_seq, verbose=0).ravel()
        preds = self.target_scaler.inverse_transform(
            preds_scaled.reshape(-1, 1)
        ).ravel()
        return np.maximum(preds, 0)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_path = path.replace(".pkl", "_keras.keras")
        self.model.save(model_path)
        model_copy = self.model
        self.model = None
        joblib.dump(self, path)
        self.model = model_copy

    @classmethod
    def load(cls, path: str) -> "LSTMForecaster":
        import tensorflow as tf
        obj = joblib.load(path)
        model_path = path.replace(".pkl", "_keras.keras")
        obj.model = tf.keras.models.load_model(model_path)
        return obj
