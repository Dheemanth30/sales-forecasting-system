# 📈 Sales Forecasting System
> End-to-End Time Series Forecasting with REST API

Forecasts **8 weeks of weekly sales** for each US state using 4 ML models and auto-selects the best performer.

---

## 📁 Project Structure

```
forecasting_system/
├── data/
│   └── raw/                    ← Excel dataset goes here
├── models/                     ← Trained models saved here (auto-created)
│   ├── metadata.json           ← Best model + metrics per state
│   └── <State>/                ← Per-state model files
│       ├── sarima.pkl
│       ├── prophet.pkl
│       ├── xgboost.pkl
│       └── lstm.pkl
├── src/
│   ├── data_loader.py          ← Load & validate Excel data
│   ├── preprocessor.py         ← Weekly resampling, outlier capping
│   ├── feature_engineer.py     ← Lag, rolling, calendar, holiday features
│   ├── trainer.py              ← Train all 4 models, evaluate, save
│   ├── evaluator.py            ← MAE / RMSE / MAPE comparison
│   ├── forecaster.py           ← Load best model → generate forecasts
│   └── models/
│       ├── arima_model.py      ← SARIMA with auto order selection
│       ├── prophet_model.py    ← Facebook Prophet + US holidays
│       ├── xgboost_model.py    ← XGBoost + recursive multi-step
│       └── lstm_model.py       ← 2-layer LSTM + sliding window
├── api/
│   └── app.py                  ← Flask REST API
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training

### Train all states (with LSTM):
```bash
cd forecasting_system
python -m src.trainer
```

### Train specific states (faster for testing):
```python
from src.trainer import train_all_states

# Train 2 states, skip LSTM
train_all_states(states=["California", "Texas"], skip_lstm=True)

# Train all states with all models
train_all_states()
```

---

## 🔮 Forecasting (Python)

```python
from src.forecaster import forecast_state

result = forecast_state("California", steps=8)
print(result)
```

---

## 🌐 REST API

### Start the API:
```bash
python api/app.py
```

### Endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/states` | All states + trained status |
| GET | `/forecast/<state>` | 8-week forecast (best model) |
| GET | `/forecast/<state>?model=Prophet` | Force a specific model |
| GET | `/forecast/<state>?weeks=12` | Custom horizon |
| GET | `/forecast/all` | All states at once |
| GET | `/models/<state>` | Model comparison metrics |
| POST | `/retrain` | Trigger retraining |

### Example Requests:
```bash
# Get forecast for California
curl http://localhost:5000/forecast/California

# Force Prophet model, 12 weeks
curl "http://localhost:5000/forecast/Texas?model=Prophet&weeks=12"

# Compare models for Florida
curl http://localhost:5000/models/Florida

# Retrain specific states
curl -X POST http://localhost:5000/retrain \
     -H "Content-Type: application/json" \
     -d '{"states": ["California", "Texas"], "skip_lstm": false}'
```

### Example Response (`/forecast/California`):
```json
{
  "state": "California",
  "model_used": "XGBoost",
  "forecast_horizon_weeks": 8,
  "last_training_date": "2023-11-26",
  "model_metrics": {
    "MAE": 15234567.89,
    "RMSE": 18901234.56,
    "MAPE": 3.24
  },
  "forecast": [
    {"week": 1, "date": "2023-12-10", "sales_forecast": 498234567.00, "lower_ci": 423499381.95, "upper_ci": 572969751.05},
    {"week": 2, "date": "2023-12-17", "sales_forecast": 502100000.00, "lower_ci": 426785000.00, "upper_ci": 577415000.00}
  ]
}
```

---

## 🧠 Models

| Model | Handles | Best For |
|-------|---------|----------|
| **SARIMA** | Trend + seasonal patterns | Stationary / linear series |
| **Prophet** | Trends + holidays + seasonality | Non-linear growth, holiday effects |
| **XGBoost** | Complex feature interactions | Series with strong lag patterns |
| **LSTM** | Long-range dependencies | Complex, non-linear temporal patterns |

---

## 📊 Feature Engineering

| Feature Group | Features Created |
|---------------|-----------------|
| Lag features | `lag_1`, `lag_7`, `lag_30` (weekly rows back) |
| Rolling stats | `rolling_mean_4w`, `rolling_std_4w`, `rolling_mean_8w`, `rolling_std_8w` |
| Calendar | `week_of_year`, `month`, `quarter`, `day_of_week`, `year` |
| Flags | `is_holiday_week`, `is_year_start`, `is_year_end` |

---

## 📏 Evaluation

- **Metric**: RMSE (primary), MAE, MAPE (secondary)
- **Split**: Last 16 weeks held out as validation (zero leakage)
- **Selection**: Lowest RMSE model is auto-selected per state

---

## 🗓️ Dataset

- **Source**: Beverages sales by US state
- **Period**: Jan 2019 – Dec 2023
- **Frequency**: Irregular → resampled to weekly
- **States**: 43 US states
