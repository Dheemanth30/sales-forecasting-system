"""
app.py
------
Flask REST API for the Sales Forecasting System.

Endpoints:
  GET  /health                        - Health check
  GET  /states                        - List all trained states
  GET  /forecast/<state>              - 8-week forecast (best model)
  GET  /forecast/<state>?model=SARIMA - Force a specific model
  GET  /forecast/<state>?weeks=4      - Custom horizon
  GET  /models/<state>                - Model comparison metrics for a state
  GET  /forecast/all                  - Forecasts for all states
  POST /retrain                       - Trigger retraining (async-style)
"""

import os
import sys
import json
import traceback
from flask import Flask, jsonify, request, abort
from flask_cors import CORS

# ── Path setup so imports work when running from project root ───
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.forecaster import forecast_state, forecast_all_states, load_metadata
from src.data_loader import get_states, load_raw_data


app = Flask(__name__)
CORS(app)   # Allow cross-origin requests (useful for frontend demos)


# ═══════════════════════════════════════════════════════════════
#  Helper
# ═══════════════════════════════════════════════════════════════

def error_response(message: str, code: int = 400):
    return jsonify({"error": message, "status": code}), code


VALID_MODELS = {"SARIMA", "Prophet", "XGBoost", "LSTM"}

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Sales Forecasting API Running Successfully",
        "available_endpoints": [
            "/health",
            "/states",
            "/forecast/<state>",
            "/forecast/all",
            "/models/<state>",
            "/retrain"
        ]
    }), 200


# ═══════════════════════════════════════════════════════════════
#  Routes
# ═══════════════════════════════════════════════════════════════

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "Sales Forecasting API",
        "version": "1.0.0",
    }), 200


@app.route("/states", methods=["GET"])
def list_states():
    """
    Returns all states available in the dataset,
    plus which ones have been trained.
    """
    try:
        raw_df = load_raw_data()
        all_states = get_states(raw_df)

        try:
            meta = load_metadata()
            trained_states = list(meta.keys())
        except FileNotFoundError:
            trained_states = []

        return jsonify({
            "total_states": len(all_states),
            "all_states": all_states,
            "trained_states": trained_states,
            "untrained_states": [s for s in all_states
                                 if s not in trained_states],
        }), 200

    except Exception as e:
        return error_response(str(e), 500)


@app.route("/forecast/<string:state>", methods=["GET"])
def forecast(state: str):
    """
    Generate 8-week sales forecast for a state.

    Query params:
      model  (str)  : Force a model — SARIMA | Prophet | XGBoost | LSTM
      weeks  (int)  : Forecast horizon (default 8, max 26)

    Example:
      GET /forecast/California
      GET /forecast/California?model=Prophet&weeks=12
    """
    # Validate model param
    model_override = request.args.get("model", None)
    if model_override and model_override not in VALID_MODELS:
        return error_response(
            f"Invalid model '{model_override}'. "
            f"Choose from: {sorted(VALID_MODELS)}", 400
        )

    # Validate weeks param
    try:
        weeks = int(request.args.get("weeks", 8))
        if weeks < 1 or weeks > 26:
            return error_response("weeks must be between 1 and 26.", 400)
    except ValueError:
        return error_response("weeks must be an integer.", 400)

    # Normalize state name (case-insensitive)
    state_normalized = state.replace("-", " ").title()

    try:
        result = forecast_state(
            state=state_normalized,
            steps=weeks,
            model_override=model_override,
        )
        return jsonify(result), 200

    except FileNotFoundError as e:
        return error_response(str(e), 404)
    except ValueError as e:
        return error_response(str(e), 404)
    except Exception as e:
        traceback.print_exc()
        return error_response(f"Forecast failed: {str(e)}", 500)


@app.route("/forecast/all", methods=["GET"])
def forecast_all():
    """Generate forecasts for all trained states."""
    try:
        weeks = int(request.args.get("weeks", 8))
        results = forecast_all_states(steps=weeks)
        return jsonify({
            "states_forecasted": len(results),
            "weeks": weeks,
            "forecasts": results,
        }), 200
    except Exception as e:
        return error_response(str(e), 500)


@app.route("/models/<string:state>", methods=["GET"])
def model_metrics(state: str):
    """
    Returns model comparison metrics for a given state.
    Shows MAE, RMSE, MAPE for all trained models.
    """
    state_normalized = state.replace("-", " ").title()
    try:
        meta = load_metadata()
        if state_normalized not in meta:
            return error_response(
                f"No trained models found for '{state_normalized}'.", 404)

        state_info = meta[state_normalized]
        return jsonify({
            "state": state_normalized,
            "best_model": state_info["best_model"],
            "train_weeks": state_info.get("train_weeks"),
            "val_weeks": state_info.get("val_weeks"),
            "last_training_date": state_info.get("last_training_date"),
            "model_metrics": state_info["metrics"],
        }), 200

    except FileNotFoundError:
        return error_response(
            "Models not found. Run training first.", 404)
    except Exception as e:
        return error_response(str(e), 500)


@app.route("/retrain", methods=["POST"])
def retrain():
    """
    Trigger model retraining.
    Accepts JSON body: {"states": ["California", "Texas"], "skip_lstm": true}
    If states is empty or not provided, trains all states.
    """
    body = request.get_json(silent=True) or {}
    states = body.get("states", None)
    skip_lstm = body.get("skip_lstm", False)
    limit = body.get("limit", None)

    # Validate model override if provided
    model_override = body.get("model_override", None)
    if model_override and model_override not in VALID_MODELS:
        return error_response(
            f"Invalid model '{model_override}'.", 400)

    # Note: In production, this would be queued as a background task.
    # Here we run synchronously for simplicity.
    try:
        from src.trainer import train_all_states
        train_all_states(states=states, skip_lstm=skip_lstm, limit=limit)
        return jsonify({
            "status": "success",
            "message": "Retraining complete.",
            "states_trained": states or "all",
        }), 200

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Retraining failed: {str(e)}", 500)


# ═══════════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🚀 Sales Forecasting API starting...")
    print("   Endpoints:")
    print("   GET  /health")
    print("   GET  /states")
    print("   GET  /forecast/<state>")
    print("   GET  /forecast/all")
    print("   GET  /models/<state>")
    print("   POST /retrain\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
