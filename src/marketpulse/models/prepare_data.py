
"""Prepare stock-market data for LSTM return forecasting."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


FEATURE_COLUMNS = [
    "Daily_Return",
    "Return_Lag_1",
    "Return_Lag_5",
    "Return_Lag_10",
    "SMA_20_Ratio",
    "SMA_50_Ratio",
    "EMA_20_Ratio",
    "RSI",
    "MACD_Ratio",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "Momentum_5",
    "Momentum_10",
    "Volume_Change",
    "Volume_Log",
    "Open_Close_Ratio",
    "High_Close_Ratio",
    "Low_Close_Ratio",
]


def prepare_lstm_data(
    data: pd.DataFrame,
    lookback: int = 60,
    train_ratio: float = 0.80,
):
    if lookback <= 0:
        raise ValueError("Lookback must be positive.")

    if not 0 < train_ratio < 1:
        raise ValueError("Train ratio must be between 0 and 1.")

    data = data.sort_values("Date").reset_index(drop=True).copy()

    data["Next_Day_Return"] = (
        data["Close"].pct_change().shift(-1)
    )

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Next_Day_Return"]
    ).reset_index(drop=True)

    features = data[FEATURE_COLUMNS].astype(float)
    targets = data["Next_Day_Return"].astype(float)

    split_index = int(len(data) * train_ratio)

    if split_index <= lookback or split_index >= len(data):
        raise ValueError("Insufficient data for the selected split.")

    # Fit scalers only on training data to prevent leakage.
    feature_scaler = MinMaxScaler()
    feature_scaler.fit(features.iloc[:split_index])

    target_scaler = StandardScaler()
    target_scaler.fit(
        targets.iloc[:split_index].to_numpy().reshape(-1, 1)
    )

    scaled_features = feature_scaler.transform(features)
    scaled_targets = target_scaler.transform(
        targets.to_numpy().reshape(-1, 1)
    ).ravel()

    X_train, y_train = [], []
    X_test, y_test = [], []
    previous_closes, actual_closes = [], []

    for i in range(lookback - 1, len(data)):
        X_sequence = scaled_features[i - lookback + 1:i + 1]
        y_value = scaled_targets[i]

        previous_close = data.loc[i, "Close"]
        actual_close = previous_close * (
            1 + data.loc[i, "Next_Day_Return"]
        )

        if i < split_index:
            X_train.append(X_sequence)
            y_train.append(y_value)
        else:
            X_test.append(X_sequence)
            y_test.append(y_value)
            previous_closes.append(previous_close)
            actual_closes.append(actual_close)

    return (
        np.array(X_train),
        np.array(y_train),
        np.array(X_test),
        np.array(y_test),
        feature_scaler,
        target_scaler,
        np.array(previous_closes),
        np.array(actual_closes),
    )
