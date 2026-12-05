from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from xgboost import XGBRegressor

from marketpulse.models.prepare_data import FEATURE_COLUMNS


LOOKBACK = 60
NUMBER_OF_FOLDS = 3


def build_lstm_model(input_shape):
    """Build an LSTM model for next-day return forecasting."""

    model = Sequential([
        Input(shape=input_shape),
        LSTM(32, return_sequences=True),
        Dropout(0.2),
        LSTM(16),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
    )

    return model


def calculate_metrics(actual, predicted):
    """Calculate RMSE and MAE."""

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    return rmse, mae


def calculate_directional_accuracy(actual, predicted):
    """Calculate directional accuracy in percentage."""

    return np.mean(
        np.sign(actual) == np.sign(predicted)
    ) * 100


def prepare_fold_data(data, train_end, test_end):
    """Prepare training and testing data for one fold."""

    features = data[FEATURE_COLUMNS].astype(float)
    targets = data["Next_Day_Return"].astype(float)

    # Fit scalers only on the current training period.
    feature_scaler = MinMaxScaler()
    feature_scaler.fit(features.iloc[:train_end])

    target_scaler = StandardScaler()
    target_scaler.fit(
        targets.iloc[:train_end].to_numpy().reshape(-1, 1)
    )

    scaled_features = feature_scaler.transform(features)

    scaled_targets = target_scaler.transform(
        targets.to_numpy().reshape(-1, 1)
    ).ravel()

    X_train = []
    y_train = []

    X_test = []
    y_test = []

    # Training sequences.
    for i in range(LOOKBACK - 1, train_end):

        X_train.append(
            scaled_features[i - LOOKBACK + 1:i + 1]
        )

        y_train.append(scaled_targets[i])

    # Testing sequences.
    # Each test sequence uses only data available up to that date.
    for i in range(train_end, test_end):

        X_test.append(
            scaled_features[i - LOOKBACK + 1:i + 1]
        )

        y_test.append(scaled_targets[i])

    return (
        np.array(X_train),
        np.array(y_train),
        np.array(X_test),
        np.array(y_test),
        feature_scaler,
        target_scaler,
    )


def main():

    # --------------------------------------------------
    # 1. Load historical stock data and features
    # --------------------------------------------------

    data = pd.read_csv("data/MSFT_features.csv")

    data = data.sort_values("Date").reset_index(drop=True)

    data["Next_Day_Return"] = (
        data["Close"].pct_change().shift(-1)
    )

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Next_Day_Return"]
    ).reset_index(drop=True)

    total_rows = len(data)

    # Divide the data into three consecutive test periods.
    test_size = int(total_rows * 0.10)

    # The first training period contains 60% of observations.
    initial_train_size = total_rows - (
        NUMBER_OF_FOLDS * test_size
    )

    print("\nMarketPulse Walk-Forward Evaluation")
    print("=" * 55)
    print(f"Total observations: {total_rows}")
    print(f"Number of folds: {NUMBER_OF_FOLDS}")
    print(f"Test observations per fold: {test_size}")

    fold_results = []

    # --------------------------------------------------
    # 2. Run three chronological evaluation folds
    # --------------------------------------------------

    for fold in range(NUMBER_OF_FOLDS):

        print(f"\n\nFOLD {fold + 1}")
        print("-" * 55)

        train_end = initial_train_size + fold * test_size
        test_end = train_end + test_size

        print(f"Training observations: {train_end}")
        print(f"Testing observations: {test_end - train_end}")

        # Prepare LSTM sequences and fold-specific scalers.
        (
            X_train,
            y_train,
            X_test,
            y_test,
            feature_scaler,
            target_scaler,
        ) = prepare_fold_data(
            data,
            train_end,
            test_end,
        )

        # Actual returns in original percentage units.
        actual_returns = target_scaler.inverse_transform(
            y_test.reshape(-1, 1)
        ).ravel()

        previous_closes = (
            data["Close"].iloc[train_end:test_end].to_numpy()
        )

        actual_closes = (
            previous_closes * (1 + actual_returns)
        )

        # --------------------------------------------------
        # 3. Train LSTM
        # --------------------------------------------------

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        lstm_model = build_lstm_model(
            input_shape=(
                X_train.shape[1],
                X_train.shape[2],
            )
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        )

        lstm_model.fit(
            X_train,
            y_train,
            validation_split=0.10,
            epochs=40,
            batch_size=32,
            callbacks=[early_stopping],
            shuffle=False,
            verbose=0,
        )

        lstm_scaled_predictions = lstm_model.predict(
            X_test,
            verbose=0,
        ).ravel()

        lstm_returns = target_scaler.inverse_transform(
            lstm_scaled_predictions.reshape(-1, 1)
        ).ravel()

        # --------------------------------------------------
        # 4. Train XGBoost
        # --------------------------------------------------

        X_train_xgb = data[FEATURE_COLUMNS].iloc[:train_end]
        X_test_xgb = data[FEATURE_COLUMNS].iloc[train_end:test_end]

        y_train_xgb = data["Next_Day_Return"].iloc[:train_end]

        xgb_model = XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
        )

        xgb_model.fit(
            X_train_xgb,
            y_train_xgb,
        )

        xgb_returns = xgb_model.predict(X_test_xgb)

        # --------------------------------------------------
        # 5. Convert returns into predicted prices
        # --------------------------------------------------

        lstm_prices = previous_closes * (1 + lstm_returns)

        xgb_prices = previous_closes * (1 + xgb_returns)

        naive_prices = previous_closes

        # --------------------------------------------------
        # 6. Evaluate each model
        # --------------------------------------------------

        predictions = {
            "LSTM": (lstm_returns, lstm_prices),
            "XGBoost": (xgb_returns, xgb_prices),
            "Naive Baseline": (
                np.zeros(len(actual_returns)),
                naive_prices,
            ),
        }

        for model_name, (predicted_returns, predicted_prices) in predictions.items():

            rmse, mae = calculate_metrics(
                actual_closes,
                predicted_prices,
            )

            directional_accuracy = calculate_directional_accuracy(
                actual_returns,
                predicted_returns,
            )

            print(f"\n{model_name}")
            print(f"RMSE: ${rmse:.4f}")
            print(f"MAE: ${mae:.4f}")
            print(f"Directional Accuracy: {directional_accuracy:.2f}%")

            fold_results.append({
                "Fold": fold + 1,
                "Model": model_name,
                "RMSE": rmse,
                "MAE": mae,
                "Directional_Accuracy": directional_accuracy,
            })

    # --------------------------------------------------
    # 7. Summarize results across all folds
    # --------------------------------------------------

    results = pd.DataFrame(fold_results)

    print("\n\nFINAL WALK-FORWARD RESULTS")
    print("=" * 65)

    summary = results.groupby("Model").agg({
        "RMSE": ["mean", "std"],
        "MAE": ["mean", "std"],
        "Directional_Accuracy": ["mean", "std"],
    }).round(4)

    print(summary)

    # --------------------------------------------------
    # 8. Save fold-level and summary results
    # --------------------------------------------------

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "walk_forward_fold_results.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "walk_forward_summary.csv"
    )

    print("\nEvaluation results saved:")
    print("artifacts/walk_forward_fold_results.csv")
    print("artifacts/walk_forward_summary.csv")


if __name__ == "__main__":
    main()
