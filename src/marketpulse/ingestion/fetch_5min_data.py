
"""MarketPulse five-minute stock data ingestion."""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = BASE_DIR / "data" / "MSFT_5min_data.csv"


def fetch_5min_data(ticker="MSFT"):

    ticker = ticker.strip().upper()

    if ticker != "MSFT":
        raise ValueError(
            "MarketPulse currently supports MSFT only."
        )

    # Fetch five-minute market observations.
    data = yf.Ticker(ticker).history(
        period="5d",
        interval="5m",
        auto_adjust=True,
        prepost=False,
    )

    if data.empty:
        raise ValueError(
            "No five-minute stock data received."
        )

    data = data.reset_index()

    data = data.rename(
        columns={"Datetime": "Timestamp"}
    )

    data = data[
        [
            "Timestamp",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]
    ].copy()

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        utc=True,
        errors="coerce",
    )

    data["Ticker"] = ticker

    # Merge with existing historical observations.
    if DATA_PATH.exists():

        existing = pd.read_csv(DATA_PATH)

        existing["Timestamp"] = pd.to_datetime(
            existing["Timestamp"],
            utc=True,
            errors="coerce",
        )

        data = pd.concat(
            [existing, data],
            ignore_index=True,
        )

    # Validate numerical values.
    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.dropna(
        subset=["Timestamp"] + numeric_columns
    )

    data = data[
        np.isfinite(data[numeric_columns]).all(axis=1)
    ]

    data = data[
        (data["Close"] > 0) &
        (data["Volume"] >= 0) &
        (data["Ticker"] == ticker)
    ]

    # Exclude the currently incomplete five-minute bar.
    now = pd.Timestamp.now(tz="UTC")

    data = data[
        data["Timestamp"] + pd.Timedelta(minutes=5)
        <= now
    ]

    # Remove duplicate observations.
    data = (
        data.drop_duplicates(
            subset=["Ticker", "Timestamp"],
            keep="last",
        )
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    if data.empty:
        raise ValueError(
            "No valid completed five-minute observations."
        )

    # Save the updated dataset.
    DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = DATA_PATH.with_suffix(".tmp")

    data.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(DATA_PATH)

    print("\nMarketPulse Five-Minute Data Ingestion")
    print("--------------------------------------")

    print(f"Ticker: {ticker}")
    print("Interval: 5 minutes")
    print(f"Total records: {len(data)}")

    print(
        f"Latest timestamp: "
        f"{data['Timestamp'].iloc[-1]}"
    )

    print(
        f"Latest price: "
        f"${data['Close'].iloc[-1]:.2f}"
    )

    print(f"Saved to: {DATA_PATH}")

    print("\nLatest five records:")
    print(data.tail().to_string(index=False))

    return data


if __name__ == "__main__":
    fetch_5min_data()
