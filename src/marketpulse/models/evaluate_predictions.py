
"""Evaluate MarketPulse predictions against actual stock prices."""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = BASE_DIR / "data" / "MSFT_stock_data.csv"
HISTORY_PATH = BASE_DIR / "data" / "prediction_history.csv"
OUTPUT_PATH = BASE_DIR / "data" / "prediction_evaluation.csv"
DAILY_OUTPUT_PATH = BASE_DIR / "data" / "prediction_daily_metrics.csv"


def evaluate_predictions():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Stock data not found: {DATA_PATH}")

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Prediction history not found: {HISTORY_PATH}"
        )

    stock_data = pd.read_csv(DATA_PATH)
    history = pd.read_csv(HISTORY_PATH)

    stock_data["Date"] = pd.to_datetime(
        stock_data["Date"].astype(str).str[:10],
        format="%Y-%m-%d"
    ).dt.date

    stock_data = stock_data.sort_values("Date").reset_index(drop=True)

    results = []

    for _, prediction in history.iterrows():
        prediction_date = pd.to_datetime(
            prediction["latest_available_date"]
        ).date()

        next_trading_day = stock_data[
            stock_data["Date"] > prediction_date
        ].head(1)

        result = {
            "prediction_timestamp_utc": prediction[
                "prediction_timestamp_utc"
            ],
            "ticker": prediction["ticker"],
            "prediction_date": prediction_date,
            "predicted_close": prediction[
                "predicted_next_day_close"
            ],
            "actual_close": np.nan,
            "actual_trading_date": None,
            "absolute_error": np.nan,
            "percentage_error": np.nan,
            "actual_return_pct": np.nan,
            "predicted_return_pct": prediction[
                "predicted_next_day_return_pct"
            ],
            "direction_correct": None,
            "evaluation_status": "Pending",
        }

        if not next_trading_day.empty:
            actual_row = next_trading_day.iloc[0]

            actual_close = float(actual_row["Close"])
            baseline_close = float(
                prediction["actual_latest_close"]
            )
            predicted_close = float(
                prediction["predicted_next_day_close"]
            )

            absolute_error = abs(predicted_close - actual_close)

            percentage_error = (
                absolute_error / actual_close
            ) * 100

            actual_return_pct = (
                (actual_close / baseline_close) - 1
            ) * 100

            predicted_return_pct = float(
                prediction["predicted_next_day_return_pct"]
            )

            direction_correct = (
                np.sign(predicted_return_pct)
                == np.sign(actual_return_pct)
            )

            result.update({
                "actual_close": round(actual_close, 2),
                "actual_trading_date": actual_row["Date"],
                "absolute_error": round(absolute_error, 4),
                "percentage_error": round(percentage_error, 4),
                "actual_return_pct": round(actual_return_pct, 4),
                "direction_correct": bool(direction_correct),
                "evaluation_status": "Evaluated",
            })

        results.append(result)

    evaluation = pd.DataFrame(results)

    # Preserve every prediction for auditing.
    evaluation.to_csv(OUTPUT_PATH, index=False)

    # Keep the latest prediction for each ticker and prediction date.
    daily_evaluation = (
        evaluation.sort_values("prediction_timestamp_utc")
        .drop_duplicates(
            subset=["ticker", "prediction_date"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    daily_evaluation.to_csv(DAILY_OUTPUT_PATH, index=False)

    evaluated = daily_evaluation[
        daily_evaluation["evaluation_status"] == "Evaluated"
    ]

    pending = len(daily_evaluation) - len(evaluated)

    print("\nMarketPulse Prediction Evaluation")
    print("---------------------------------")
    print(f"Total prediction records: {len(evaluation)}")
    print(f"Unique daily forecasts: {len(daily_evaluation)}")
    print(f"Evaluated daily forecasts: {len(evaluated)}")
    print(f"Pending daily forecasts: {pending}")

    if not evaluated.empty:
        print(
            f"Mean Absolute Error: "
            f"${evaluated['absolute_error'].mean():.4f}"
        )
        print(
            f"Mean Absolute Percentage Error: "
            f"{evaluated['percentage_error'].mean():.4f}%"
        )
        print(
            f"Directional Accuracy: "
            f"{evaluated['direction_correct'].mean() * 100:.2f}%"
        )
    else:
        print("No unique forecasts have an available actual closing price.")

    print(f"\nDetailed evaluation: {OUTPUT_PATH}")
    print(f"Daily metrics: {DAILY_OUTPUT_PATH}")

    return daily_evaluation


if __name__ == "__main__":
    evaluate_predictions()
