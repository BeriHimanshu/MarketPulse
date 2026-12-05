
"""Compare LSTM architectures for MarketPulse."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

from marketpulse.models.prepare_data import prepare_lstm_data


CONFIGURATIONS = {
    "A": {
        "units": [64],
        "dropout": 0.2,
    },
    "B": {
        "units": [64, 32],
        "dropout": 0.2,
    },
    "C": {
        "units": [100, 100],
        "dropout": 0.2,
    },
}


def build_model(input_shape, units, dropout):
    model = Sequential()
    model.add(Input(shape=input_shape))

    for index, unit_count in enumerate(units):
        return_sequences = index < len(units) - 1

        model.add(
            LSTM(
                unit_count,
                return_sequences=return_sequences,
            )
        )
        model.add(Dropout(dropout))

    model.add(Dense(25, activation="relu"))
    model.add(Dense(1))

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
    )

    return model


def calculate_metrics(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    return rmse, mae


def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    data_path = Path("data/MSFT_features.csv")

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

    # Reserve the last 15% of training sequences for validation.
    validation_index = int(len(X_train) * 0.85)

    X_fit = X_train[:validation_index]
    y_fit = y_train[:validation_index]

    X_validation = X_train[validation_index:]
    y_validation = y_train[validation_index:]

    results = []

    best_validation_rmse = float("inf")
    best_configuration = None

    print("MarketPulse LSTM Architecture Tuning")
    print("=" * 55)
    print(f"Training sequences: {len(X_fit)}")
    print(f"Validation sequences: {len(X_validation)}")
    print(f"Test sequences: {len(X_test)}")

    for name, config in CONFIGURATIONS.items():
        print(f"\nConfiguration {name}")
        print("-" * 45)

        tf.keras.backend.clear_session()
        tf.random.set_seed(42)
        np.random.seed(42)

        model = build_model(
            input_shape=(X_train.shape[1], X_train.shape[2]),
            units=config["units"],
            dropout=config["dropout"],
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )

        model.fit(
            X_fit,
            y_fit,
            validation_data=(X_validation, y_validation),
            epochs=60,
            batch_size=32,
            callbacks=[early_stopping],
            shuffle=False,
            verbose=0,
        )

        validation_predictions = model.predict(
            X_validation,
            verbose=0,
        ).ravel()

        validation_actual = target_scaler.inverse_transform(
            y_validation.reshape(-1, 1)
        ).ravel()

        validation_predictions = target_scaler.inverse_transform(
            validation_predictions.reshape(-1, 1)
        ).ravel()

        validation_rmse, validation_mae = calculate_metrics(
            validation_actual,
            validation_predictions,
        )

        print(f"Validation RMSE: {validation_rmse:.6f}")
        print(f"Validation MAE: {validation_mae:.6f}")
        print(
            f"Training epochs: "
            f"{len(model.history.history['loss']) if model.history else 'N/A'}"
        )

        results.append({
            "Configuration": name,
            "Units": str(config["units"]),
            "Validation_RMSE": validation_rmse,
            "Validation_MAE": validation_mae,
        })

        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_configuration = name

    results_df = pd.DataFrame(results).sort_values(
        "Validation_RMSE"
    )

    print("\nArchitecture Comparison")
    print("=" * 55)
    print(results_df.to_string(index=False))

    print(f"\nSelected configuration: {best_configuration}")

    # Train the selected architecture using all training sequences.
    selected = CONFIGURATIONS[best_configuration]

    tf.keras.backend.clear_session()
    tf.random.set_seed(42)
    np.random.seed(42)

    final_model = build_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        units=selected["units"],
        dropout=selected["dropout"],
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    final_model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=60,
        batch_size=32,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=0,
    )

    # Evaluate the selected architecture on the untouched test set.
    predicted_scaled = final_model.predict(
        X_test,
        verbose=0,
    ).ravel()

    predicted_returns = target_scaler.inverse_transform(
        predicted_scaled.reshape(-1, 1)
    ).ravel()

    actual_returns = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).ravel()

    predicted_closes = previous_closes * (1 + predicted_returns)

    rmse, mae = calculate_metrics(
        actual_closes,
        predicted_closes,
    )

    baseline_rmse, baseline_mae = calculate_metrics(
        actual_closes,
        previous_closes,
    )

    directional_accuracy = np.mean(
        np.sign(actual_returns) == np.sign(predicted_returns)
    ) * 100

    print("\nFinal Test Results")
    print("=" * 55)
    print(f"Selected configuration: {best_configuration}")
    print(f"LSTM RMSE: ${rmse:.4f}")
    print(f"LSTM MAE: ${mae:.4f}")
    print(f"Baseline RMSE: ${baseline_rmse:.4f}")
    print(f"Baseline MAE: ${baseline_mae:.4f}")
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    print(
        f"Predicted return range: "
        f"{predicted_returns.min():.4%} to "
        f"{predicted_returns.max():.4%}"
    )

    model_path = Path("artifacts/tuned_lstm_model.keras")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    final_model.save(model_path)

    results_path = Path("artifacts/lstm_tuning_results.csv")
    results_df.to_csv(results_path, index=False)

    print(f"\nSelected model saved to: {model_path}")
    print(f"Tuning results saved to: {results_path}")


if __name__ == "__main__":
    main()
