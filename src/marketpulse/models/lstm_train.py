from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from marketpulse.models.prepare_data import prepare_lstm_data


def build_lstm_model(input_shape):
    """Create the LSTM forecasting model."""

    model = Sequential([
        Input(shape=input_shape),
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

    return model


def main():
    data = pd.read_csv("data/MSFT_features.csv")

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

    model = build_lstm_model(
        input_shape=(X_train.shape[1], X_train.shape[2])
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1,
    )

    predictions_scaled = model.predict(X_test, verbose=0).ravel()

    predictions_returns = target_scaler.inverse_transform(
        predictions_scaled.reshape(-1, 1)
    ).ravel()

    actual_returns = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).ravel()

    predictions = previous_closes * (1 + predictions_returns)
    actual = actual_closes

    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mae = mean_absolute_error(actual, predictions)

    naive_predictions = previous_closes

    naive_rmse = np.sqrt(
        mean_squared_error(actual, naive_predictions)
    )
    naive_mae = mean_absolute_error(actual, naive_predictions)

    print("\nLSTM Model Evaluation")
    print(f"LSTM RMSE: ${rmse:.4f}")
    print(f"LSTM MAE: ${mae:.4f}")

    print("\nNaive Baseline Evaluation")
    print(f"Baseline RMSE: ${naive_rmse:.4f}")
    print(f"Baseline MAE: ${naive_mae:.4f}")

    print("\nPrice Ranges")
    print(f"Actual: ${actual.min():.2f} to ${actual.max():.2f}")
    print(
        f"LSTM predictions: "
        f"${predictions.min():.2f} to ${predictions.max():.2f}"
    )

    print("\nReturn Metrics")
    print(
        f"Actual daily returns: "
        f"{actual_returns.min():.4%} to {actual_returns.max():.4%}"
    )
    print(
        f"Predicted daily returns: "
        f"{predictions_returns.min():.4%} to "
        f"{predictions_returns.max():.4%}"
    )

    model_dir = Path("artifacts")
    model_dir.mkdir(exist_ok=True)

    model.save(model_dir / "lstm_model.keras")

    print("\nModel saved to artifacts/lstm_model.keras")


if __name__ == "__main__":
    main()
