
"""MarketPulse hourly stock data ingestion."""

from pathlib import Path

import pandas as pd
import yfinance as yf


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = BASE_DIR / "data" / "MSFT_hourly_data.csv"


def fetch_hourly_data(ticker="MSFT"):

    ticker = ticker.strip().upper()

    data = yf.Ticker(ticker).history(
        period="5d",
        interval="1h",
        auto_adjust=True,
        prepost=False
    )

    if data.empty:
        raise ValueError("No hourly stock data received.")

    data = data.reset_index()

    data = data.rename(
        columns={"Datetime": "Timestamp"}
    )

    data = data[
        ["Timestamp", "Open", "High",
         "Low", "Close", "Volume"]
    ].copy()

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"], utc=True
    )

    data["Ticker"] = ticker

    data = data.dropna(
        subset=["Timestamp", "Close"]
    )

    if DATA_PATH.exists():

        existing = pd.read_csv(DATA_PATH)

        existing["Timestamp"] = pd.to_datetime(
            existing["Timestamp"], utc=True
        )

        data = pd.concat(
            [existing, data],
            ignore_index=True
        )

    data = (
        data.drop_duplicates(
            subset=["Ticker", "Timestamp"],
            keep="last"
        )
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    DATA_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    data.to_csv(DATA_PATH, index=False)

    print("\nMarketPulse Hourly Data Ingestion")
    print("--------------------------------")
    print(f"Ticker: {ticker}")
    print(f"Total hourly records: {len(data)}")
    print(f"Latest timestamp: {data['Timestamp'].iloc[-1]}")
    print(f"Latest price: ${data['Close'].iloc[-1]:.2f}")
    print(f"Saved to: {DATA_PATH}")

    print("\nLatest five records:")
    print(data.tail().to_string(index=False))

    return data


if __name__ == "__main__":
    fetch_hourly_data()
