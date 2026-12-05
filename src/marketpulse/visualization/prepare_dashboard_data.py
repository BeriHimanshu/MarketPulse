
"""Prepare Power BI-ready stock and prediction datasets."""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[3]

STOCK_DATA_PATH = BASE_DIR / "data" / "MSFT_stock_data.csv"
DAILY_METRICS_PATH = BASE_DIR / "data" / "prediction_daily_metrics.csv"

OUTPUT_PATH = BASE_DIR / "data" / "powerbi_dashboard_data.csv"


def prepare_dashboard_data():
    if not STOCK_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Stock dataset not found: {STOCK_DATA_PATH}"
        )

    if not DAILY_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Daily prediction metrics not found: {DAILY_METRICS_PATH}"
        )

    # Load historical stock prices.
    stock_data = pd.read_csv(STOCK_DATA_PATH)

    # Load evaluated daily predictions.
    predictions = pd.read_csv(DAILY_METRICS_PATH)

    # Standardize date columns.grep -n -A3 'stock_data\["Date"\]' src/marketpulse/visualization/prepare_dashboard_data.py
    stock_data["Date"] = pd.to_datetime(
    stock_data["Date"]
    ).dt.date

    predictions["prediction_date"] = pd.to_datetime(
        predictions["prediction_date"]
    ).dt.date

    predictions["actual_trading_date"] = pd.to_datetime(
        predictions["actual_trading_date"], errors="coerce"
    ).dt.date

    # Rename columns for clearer dashboard labels.
    stock_data = stock_data.rename(
        columns={
            "Date": "date",
            "Close": "actual_close",
            "Open": "open_price",
            "High": "high_price",
            "Low": "low_price",
            "Volume": "volume",
        }
    )

    # Keep useful historical stock fields.
    stock_columns = [
        "date",
        "open_price",
        "high_price",
        "low_price",
        "actual_close",
        "volume",
    ]

    dashboard_data = stock_data[stock_columns].copy()

    # Add prediction information to the matching actual trading date.
    prediction_columns = [
        "actual_trading_date",
        "predicted_close",
        "absolute_error",
        "percentage_error",
        "actual_return_pct",
        "predicted_return_pct",
        "direction_correct",
        "evaluation_status",
    ]

    prediction_data = predictions[prediction_columns].copy()

    prediction_data = prediction_data.rename(
        columns={"actual_trading_date": "date"}
    )

    dashboard_data = dashboard_data.merge(
        prediction_data,
        on="date",
        how="left",
    )

    # Add useful dashboard fields.
    dashboard_data["ticker"] = "MSFT"

    dashboard_data = dashboard_data.sort_values(
        "date"
    ).reset_index(drop=True)

    # Save the Power BI-ready dataset.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dashboard_data.to_csv(OUTPUT_PATH, index=False)

    print("\nMarketPulse Dashboard Dataset Created")
    print("-------------------------------------")
    print(f"Historical stock records: {len(stock_data)}")
    print(f"Prediction records: {len(predictions)}")
    print(f"Dashboard records: {len(dashboard_data)}")
    print(f"Columns: {len(dashboard_data.columns)}")
    print(f"Saved to: {OUTPUT_PATH}")

    print("\nLatest dashboard records:")
    print(dashboard_data.tail(5).to_string(index=False))

    return dashboard_data


if __name__ == "__main__":
    prepare_dashboard_data()
