
"""Train and evaluate the MarketPulse XGBoost model."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from marketpulse.models.prepare_data import FEATURE_COLUMNS


def calculate_metrics(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    return rmse, mae


def main():
    np.random.seed(42)

    data_path = Path("data/MSFT_features.csv")
    model_path = Path("artifacts/xgboost_model.json")

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = pd.read_csv(data_path)
    data = data.sort_values("Date").reset_index(drop=True)

    data["Next_Day_Return"] = (
        data["Close"].pct_change().shift(-1)
    )

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Next_Day_Return"]
    ).reset_index(drop=True)

    X = data[FEATURE_COLUMNS].astype(float)
    y = data["Next_Day_Return"].astype(float)

    split_index = int(len(data) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    previous_closes = data["Close"].iloc[split_index:].to_numpy()

    actual_closes = (
        previous_closes * (1 + y_test.to_numpy())
    )

    print("Training MarketPulse XGBoost...")
    print(f"Training observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")
    print(f"Number of features: {len(FEATURE_COLUMNS)}")

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predicted_returns = model.predict(X_test)

    predicted_closes = (
        previous_closes * (1 + predicted_returns)
    )

    baseline_closes = previous_closes

    xgb_rmse, xgb_mae = calculate_metrics(
        actual_closes,
        predicted_closes,
    )

    baseline_rmse, baseline_mae = calculate_metrics(
        actual_closes,
        baseline_closes,
    )

    directional_accuracy = np.mean(
        np.sign(y_test.to_numpy()) == np.sign(predicted_returns)
    ) * 100

    print("\nXGBoost Evaluation Results")
    print("=" * 45)
    print(f"XGBoost RMSE: ${xgb_rmse:.4f}")
    print(f"XGBoost MAE: ${xgb_mae:.4f}")
    print(f"Baseline RMSE: ${baseline_rmse:.4f}")
    print(f"Baseline MAE: ${baseline_mae:.4f}")
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    print("\nPrediction Diagnostics")
    print("-" * 45)
    print(
        f"Actual return range: "
        f"{y_test.min():.4%} to {y_test.max():.4%}"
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

    # Display the most influential features.
    importance = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLUMNS,
    ).sort_values(ascending=False)

    print("\nTop 10 Feature Importances")
    print("-" * 45)
    print(importance.head(10).to_string())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)

    print(f"\nXGBoost model saved to: {model_path}")


if __name__ == "__main__":
    main()
