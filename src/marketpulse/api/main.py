"""MarketPulse FastAPI application."""

from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
import json

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from xgboost import XGBRegressor
from fastapi import FastAPI, HTTPException
from marketpulse.features.build_features import build_features


BASE_DIR = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATA_PATH = BASE_DIR / "data" / "MSFT_stock_data.csv"
PREDICTION_HISTORY_PATH = (
    BASE_DIR / "data" / "prediction_history.csv"
)

LSTM_MODEL_PATH = ARTIFACTS_DIR / "tuned_lstm_model.keras"
XGBOOST_MODEL_PATH = ARTIFACTS_DIR / "xgboost_model.json"

FEATURE_SCALER_PATH = (
    ARTIFACTS_DIR / "lstm_feature_scaler.joblib"
)

TARGET_SCALER_PATH = (
    ARTIFACTS_DIR / "lstm_target_scaler.joblib"
)

METADATA_PATH = ARTIFACTS_DIR / "lstm_metadata.json"

LSTM_WEIGHT = 0.50
XGBOOST_WEIGHT = 0.50


app = FastAPI(
    title="MarketPulse API",
    description=(
        "Near-Real-Time Stock Forecasting "
        "and Analytics Platform"
    ),
    version="2.0.0",
)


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

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    lstm_model = tf.keras.models.load_model(
        LSTM_MODEL_PATH,
        compile=False,
    )

    xgboost_model = XGBRegressor()
    xgboost_model.load_model(XGBOOST_MODEL_PATH)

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


def save_prediction(record: dict):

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

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Stock data not found: {DATA_PATH}"
        )

    stock_data = pd.read_csv(DATA_PATH)
    features = build_features(stock_data)

    feature_columns = metadata["feature_columns"]
    lookback = metadata["lookback"]

    if len(features) < lookback:
        raise ValueError(
            "Insufficient historical data."
        )

    # -----------------------------------------
    # LSTM prediction
    # -----------------------------------------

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

    # -----------------------------------------
    # XGBoost prediction
    # -----------------------------------------

    xgboost_input = (
        features[feature_columns]
        .tail(1)
        .astype(float)
    )

    xgboost_return = float(
        xgboost_model.predict(xgboost_input)[0]
    )

    # -----------------------------------------
    # Ensemble prediction
    # -----------------------------------------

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

    predicted_close = latest_close * (
        1 + ensemble_return
    )

    if predicted_close <= 0:
        raise ValueError("Invalid predicted price.")

    # Preserve the existing CSV schema.

    prediction_record = {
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

    model_details = {
        "lstm_predicted_close": round(
            latest_close * (1 + lstm_return), 2
        ),

        "xgboost_predicted_close": round(
            latest_close * (1 + xgboost_return), 2
        ),

        "lstm_weight": LSTM_WEIGHT,

        "xgboost_weight": XGBOOST_WEIGHT,
    }

    return prediction_record, model_details


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "MarketPulse",
        "version": "2.0.0",
    }


@app.get("/predict")
def predict_stock():

    try:

        record, model_details = generate_prediction()

        response = record.copy()

        response["latest_available_close"] = (
            record["actual_latest_close"]
        )

        response.update(model_details)

        return response

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error),
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
