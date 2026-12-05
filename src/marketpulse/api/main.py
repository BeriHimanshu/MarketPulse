"""MarketPulse FastAPI application."""

import os
import json
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from xgboost import XGBRegressor
from fastapi import FastAPI, HTTPException

from marketpulse.features.build_features import build_features
from marketpulse.storage.azure_blob import read_csv_from_azure


BASE_DIR = Path(__file__).resolve().parents[3]

ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"

DATA_PATH = DATA_DIR / "MSFT_stock_data.csv"

PREDICTION_HISTORY_PATH = (
    DATA_DIR / "prediction_history.csv"
)

LSTM_MODEL_PATH = (
    ARTIFACTS_DIR / "tuned_lstm_model.keras"
)

XGBOOST_MODEL_PATH = (
    ARTIFACTS_DIR / "xgboost_model.json"
)

FEATURE_SCALER_PATH = (
    ARTIFACTS_DIR / "lstm_feature_scaler.joblib"
)

TARGET_SCALER_PATH = (
    ARTIFACTS_DIR / "lstm_target_scaler.joblib"
)

METADATA_PATH = (
    ARTIFACTS_DIR / "lstm_metadata.json"
)

LSTM_WEIGHT = 0.50
XGBOOST_WEIGHT = 0.50

app = FastAPI(
    title="MarketPulse API",
    description=(
        "Near-Real-Time Stock Forecasting "
        "and Analytics Platform"
    ),
    version="2.1.0",
)


def get_data_source():

    source = os.getenv(
        "MARKETPULSE_DATA_SOURCE",
        "local",
    ).lower()

    if source not in ("local", "azure"):
        raise ValueError("Invalid data source.")

    return source


def load_dataset(filename):

    if get_data_source() == "azure":
        return read_csv_from_azure(filename)

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(str(path))

    return pd.read_csv(path)


@lru_cache(maxsize=1)
def load_artifacts():

    required_files = [
        LSTM_MODEL_PATH,
        XGBOOST_MODEL_PATH,
        FEATURE_SCALER_PATH,
        TARGET_SCALER_PATH,
        METADATA_PATH,
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts: {missing}"
        )

    with METADATA_PATH.open("r") as file:
        metadata = json.load(file)

    lstm_model = tf.keras.models.load_model(
        LSTM_MODEL_PATH,
        compile=False,
    )

    xgboost_model = XGBRegressor()

    xgboost_model.load_model(
        XGBOOST_MODEL_PATH
    )

    feature_scaler = joblib.load(
        FEATURE_SCALER_PATH
    )

    target_scaler = joblib.load(
        TARGET_SCALER_PATH
    )

    return (
        lstm_model,
        xgboost_model,
        feature_scaler,
        target_scaler,
        metadata,
    )


def save_prediction(record):

    PREDICTION_HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    history = pd.DataFrame([record])

    history.to_csv(
        PREDICTION_HISTORY_PATH,
        mode="a",
        header=(
            not PREDICTION_HISTORY_PATH.exists()
            or PREDICTION_HISTORY_PATH.stat().st_size == 0
        ),
        index=False,
    )


def generate_prediction():

    (
        lstm_model,
        xgboost_model,
        feature_scaler,
        target_scaler,
        metadata,
    ) = load_artifacts()

    # The automation pipeline uses validated local data.
    stock_data = pd.read_csv(DATA_PATH)

    features = build_features(stock_data)

    feature_columns = metadata["feature_columns"]
    lookback = metadata["lookback"]

    if len(features) < lookback:
        raise ValueError(
            "Insufficient historical data."
        )

    latest_features = (
        features[feature_columns]
        .tail(lookback)
        .astype(float)
    )

    scaled_features = feature_scaler.transform(
        latest_features
    )

    lstm_input = np.expand_dims(
        scaled_features,
        axis=0,
    )

    scaled_prediction = lstm_model.predict(
        lstm_input,
        verbose=0,
    )

    lstm_return = float(
        target_scaler.inverse_transform(
            scaled_prediction.reshape(-1, 1)
        )[0, 0]
    )

    xgboost_input = (
        features[feature_columns]
        .tail(1)
        .astype(float)
    )

    xgboost_return = float(
        xgboost_model.predict(xgboost_input)[0]
    )

    ensemble_return = (
        LSTM_WEIGHT * lstm_return
        + XGBOOST_WEIGHT * xgboost_return
    )

    if not np.isfinite(ensemble_return):
        raise ValueError("Invalid model prediction.")

    latest_close = float(
        features["Close"].iloc[-1]
    )

    latest_date = pd.to_datetime(
        features["Date"].iloc[-1]
    ).date().isoformat()

    predicted_close = (
        latest_close * (1 + ensemble_return)
    )

    if predicted_close <= 0:
        raise ValueError("Invalid predicted price.")

    record = {
        "prediction_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "ticker": metadata["ticker"],
        "latest_available_date": latest_date,
        "actual_latest_close": round(
            latest_close, 2
        ),
        "predicted_next_day_return_pct": round(
            ensemble_return * 100, 4
        ),
        "predicted_next_day_close": round(
            predicted_close, 2
        ),
        "lookback_days": lookback,
        "model": "Tuned LSTM + XGBoost Ensemble",
    }

    details = {
        "lstm_predicted_close": round(
            latest_close * (1 + lstm_return), 2
        ),
        "xgboost_predicted_close": round(
            latest_close * (1 + xgboost_return), 2
        ),
        "lstm_weight": LSTM_WEIGHT,
        "xgboost_weight": XGBOOST_WEIGHT,
    }

    return record, details


def get_latest_saved_prediction():

    history = load_dataset(
        "prediction_history.csv"
    )

    if history.empty:
        raise ValueError(
            "No saved forecasts available."
        )

    history["prediction_timestamp_utc"] = (
        pd.to_datetime(
            history["prediction_timestamp_utc"],
            utc=True,
        )
    )

    history = history.sort_values(
        "prediction_timestamp_utc"
    )

    latest = history.iloc[-1].to_dict()

    latest["prediction_timestamp_utc"] = (
        latest["prediction_timestamp_utc"].isoformat()
    )

    latest["latest_available_close"] = (
        latest["actual_latest_close"]
    )

    latest["forecast_source"] = "stored"

    latest["data_source"] = get_data_source()

    return latest


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "MarketPulse",
        "version": "2.1.0",
        "data_source": get_data_source(),
    }


@app.get("/predict")
def predict_stock():

    try:

        if get_data_source() == "azure":
            return get_latest_saved_prediction()

        record, details = generate_prediction()

        response = record.copy()

        response["latest_available_close"] = (
            record["actual_latest_close"]
        )

        response.update(details)

        response["forecast_source"] = (
            "on_demand_test"
        )

        response["data_source"] = "local"

        return response

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Forecast temporarily unavailable.",
        )


@app.get("/market/latest")
def latest_market_data():

    try:

        hourly = load_dataset(
            "MSFT_hourly_data.csv"
        )

        hourly["Timestamp"] = pd.to_datetime(
            hourly["Timestamp"],
            utc=True,
        )

        hourly = hourly.sort_values(
            "Timestamp"
        )

        latest = hourly.iloc[-1]

        return {
            "ticker": str(latest["Ticker"]),
            "timestamp_utc": latest[
                "Timestamp"
            ].isoformat(),
            "open": float(latest["Open"]),
            "high": float(latest["High"]),
            "low": float(latest["Low"]),
            "close": float(latest["Close"]),
            "volume": int(latest["Volume"]),
            "data_source": get_data_source(),
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Market data temporarily unavailable.",
        )


@app.get("/metrics")
def prediction_metrics():

    try:

        metrics = load_dataset(
            "prediction_daily_metrics.csv"
        )

        evaluated = metrics[
            metrics["evaluation_status"] == "Evaluated"
        ]

        pending = metrics[
            metrics["evaluation_status"] == "Pending"
        ]

        if evaluated.empty:

            mae = None
            mape = None
            accuracy = None

        else:

            mae = round(
                float(
                    evaluated["absolute_error"].mean()
                ),
                4,
            )

            mape = round(
                float(
                    evaluated["percentage_error"].mean()
                ),
                4,
            )

            accuracy = round(
                float(
                    evaluated["direction_correct"]
                    .astype(str)
                    .str.lower()
                    .eq("true")
                    .mean()
                ) * 100,
                2,
            )

        return {
            "total_daily_forecasts": len(metrics),
            "evaluated_forecasts": len(evaluated),
            "pending_forecasts": len(pending),
            "mae": mae,
            "mape_pct": mape,
            "directional_accuracy_pct": accuracy,
            "data_source": get_data_source(),
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Metrics temporarily unavailable.",
        )
