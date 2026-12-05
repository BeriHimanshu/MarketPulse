
"""Train and evaluate the MarketPulse LSTM forecasting model."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

from marketpulse.models.prepare_data import prepare_lstm_data


def calculate_metrics(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    return rmse, mae


def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    data_path = Path("data/MSFT_features.csv")
    model_path = Path("artifacts/lstm_model.keras")

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = pd.read_csv(data_path)

    (
        X_train,
        y_train,
        X_test,
        y_test,
        feature_scaler,
        target_scaler,
        previous_closes,
        actual_closes,
    ) = prepare_lstm_data(data)

    print("Training MarketPulse LSTM...")
    print(f"Training sequences: {X_train.shape}")
    print(f"Testing sequences: {X_test.shape}")
    print(f"Number of features: {X_train.shape[2]}")

    model = Sequential([
        Input(shape=(X_train.shape[1], X_train.shape[2])),
        LSTM(100, return_sequences=True),
        Dropout(0.2),
        LSTM(100),
        Dropout(0.2),
        Dense(25, activation="relu"),
        Dense(1),
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1,
    )

    predicted_scaled_returns = model.predict(
        X_test,
        verbose=0,
    ).ravel()

    predicted_returns = target_scaler.inverse_transform(
        predicted_scaled_returns.reshape(-1, 1)
    ).ravel()

    actual_returns = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).ravel()

    predicted_closes = previous_closes * (1 + predicted_returns)

    # Naive forecast: assume the next day's return is zero.
    baseline_closes = previous_closes

    lstm_rmse, lstm_mae = calculate_metrics(
        actual_closes,
        predicted_closes,
    )

    baseline_rmse, baseline_mae = calculate_metrics(
        actual_closes,
        baseline_closes,
    )

    directional_accuracy = np.mean(
        np.sign(actual_returns) == np.sign(predicted_returns)
    ) * 100

    print("\nLSTM Evaluation Results")
    print("=" * 45)
    print(f"LSTM RMSE: ${lstm_rmse:.4f}")
    print(f"LSTM MAE: ${lstm_mae:.4f}")
    print(f"Baseline RMSE: ${baseline_rmse:.4f}")
    print(f"Baseline MAE: ${baseline_mae:.4f}")
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    print("\nPrediction Diagnostics")
    print("-" * 45)
    print(
        f"Actual return range: "
        f"{actual_returns.min():.4%} to {actual_returns.max():.4%}"
    )
    print(
        f"Predicted return range: "
        f"{predicted_returns.min():.4%} to {predicted_returns.max():.4%}"
    )
    print(
        f"Predicted positive returns: "
        f"{np.sum(predicted_returns > 0)}"
    )
    print(
        f"Predicted negative returns: "
        f"{np.sum(predicted_returns < 0)}"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    print(f"\nLSTM model saved to: {model_path}")
    print(f"Training stopped after {len(history.history['loss'])} epochs.")


if __name__ == "__main__":
    main()
