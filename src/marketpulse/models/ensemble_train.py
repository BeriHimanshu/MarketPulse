
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model
from xgboost import XGBRegressor

from marketpulse.models.prepare_data import (
    FEATURE_COLUMNS,
    prepare_lstm_data,
)


def calculate_metrics(actual, predicted):
    """Calculate price-based forecasting metrics."""

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    return rmse, mae


def calculate_directional_accuracy(actual_returns, predicted_returns):
    """Calculate percentage of correctly predicted return directions."""

    return np.mean(
        np.sign(actual_returns) == np.sign(predicted_returns)
    ) * 100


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

    actual_returns = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).ravel()


    lstm_path = Path("artifacts/lstm_model.keras")

    if not lstm_path.exists():
        raise FileNotFoundError(
            "LSTM model not found. Run lstm_train.py first."
        )

    lstm_model = load_model(lstm_path)

    lstm_predictions_scaled = lstm_model.predict(
        X_test,
        verbose=0,
    ).ravel()

    lstm_predictions_returns = target_scaler.inverse_transform(
        lstm_predictions_scaled.reshape(-1, 1)
    ).ravel()

    # --------------------------------------------------
    # 4. Load trained XGBoost model
    # --------------------------------------------------

    xgboost_path = Path("artifacts/xgboost_model.json")

    if not xgboost_path.exists():
        raise FileNotFoundError(
            "XGBoost model not found. Run xgboost_train.py first."
        )

    xgboost_model = XGBRegressor()
    xgboost_model.load_model(xgboost_path)

    # Use the same chronological split as XGBoost training.
    xgb_data = data.sort_values("Date").reset_index(drop=True).copy()

    xgb_data["Next_Day_Return"] = (
        xgb_data["Close"].pct_change().shift(-1)
    )

    xgb_data = xgb_data.dropna(
        subset=FEATURE_COLUMNS + ["Next_Day_Return"]
    ).reset_index(drop=True)

    split_index = int(len(xgb_data) * 0.80)

    X_test_xgb = xgb_data[FEATURE_COLUMNS].iloc[split_index:]

    xgboost_predictions_returns = xgboost_model.predict(
        X_test_xgb
    )

    # --------------------------------------------------
    # 5. Combine model predictions
    # --------------------------------------------------

    if not (
        len(lstm_predictions_returns)
        == len(xgboost_predictions_returns)
        == len(actual_returns)
        == len(previous_closes)
    ):
        raise ValueError(
            "Prediction lengths do not match. Check data splits."
        )

    # Equal weighting: 50% LSTM and 50% XGBoost.
    lstm_weight = 0.50
    xgboost_weight = 0.50

    ensemble_predictions_returns = (
        lstm_weight * lstm_predictions_returns
        + xgboost_weight * xgboost_predictions_returns
    )

    # --------------------------------------------------
    # 6. Convert returns into closing prices
    # --------------------------------------------------

    lstm_predictions_prices = (
        previous_closes * (1 + lstm_predictions_returns)
    )

    xgboost_predictions_prices = (
        previous_closes * (1 + xgboost_predictions_returns)
    )

    ensemble_predictions_prices = (
        previous_closes * (1 + ensemble_predictions_returns)
    )

    # Naive baseline: tomorrow's price equals today's price.
    naive_predictions_prices = previous_closes

    # --------------------------------------------------
    # 7. Evaluate all forecasting approaches
    # --------------------------------------------------

    results = {}

    predictions = {
        "LSTM": lstm_predictions_prices,
        "XGBoost": xgboost_predictions_prices,
        "Ensemble": ensemble_predictions_prices,
        "Naive Baseline": naive_predictions_prices,
    }

    for model_name, model_predictions in predictions.items():

        rmse, mae = calculate_metrics(
            actual_closes,
            model_predictions,
        )

        results[model_name] = {
            "RMSE": rmse,
            "MAE": mae,
        }

    # --------------------------------------------------
    # 8. Display evaluation results
    # --------------------------------------------------

    print("\nMarketPulse Model Comparison")
    print("-" * 55)

    for model_name, metrics in results.items():

        print(f"\n{model_name}")
        print(f"RMSE: ${metrics['RMSE']:.4f}")
        print(f"MAE:  ${metrics['MAE']:.4f}")

    # --------------------------------------------------
    # 9. Directional accuracy comparison
    # --------------------------------------------------

    print("\nDirectional Accuracy")
    print("-" * 55)

    for model_name, predicted_returns in {
        "LSTM": lstm_predictions_returns,
        "XGBoost": xgboost_predictions_returns,
        "Ensemble": ensemble_predictions_returns,
    }.items():

        accuracy = calculate_directional_accuracy(
            actual_returns,
            predicted_returns,
        )

        print(f"{model_name}: {accuracy:.2f}%")

    # --------------------------------------------------
    # 10. Identify the best model by RMSE
    # --------------------------------------------------

    best_model = min(
        results,
        key=lambda name: results[name]["RMSE"],
    )

    print("\nBest Model Based on RMSE")
    print(f"{best_model}: ${results[best_model]['RMSE']:.4f}")

    # --------------------------------------------------
    # 11. Save ensemble predictions
    # --------------------------------------------------

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_results = pd.DataFrame({
        "Previous_Close": previous_closes,
        "Actual_Close": actual_closes,
        "LSTM_Predicted_Close": lstm_predictions_prices,
        "XGBoost_Predicted_Close": xgboost_predictions_prices,
        "Ensemble_Predicted_Close": ensemble_predictions_prices,
        "Naive_Predicted_Close": naive_predictions_prices,
        "Actual_Return": actual_returns,
        "LSTM_Predicted_Return": lstm_predictions_returns,
        "XGBoost_Predicted_Return": xgboost_predictions_returns,
        "Ensemble_Predicted_Return": ensemble_predictions_returns,
    })

    output_path = output_dir / "ensemble_predictions.csv"

    prediction_results.to_csv(
        output_path,
        index=False,
    )

    print(f"\nEnsemble predictions saved to: {output_path}")


if __name__ == "__main__":
    main()
