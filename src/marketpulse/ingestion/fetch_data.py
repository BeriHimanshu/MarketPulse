import pandas as pd
import yfinance as yf


def fetch_stock_data(
    ticker: str = "MSFT",
    period: str = "15y",
) -> pd.DataFrame:

    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Ticker cannot be empty.")

    if not period.strip():
        raise ValueError("Period cannot be empty.")

    data = yf.Ticker(ticker).history(
        period=period,
        auto_adjust=True,
    )

    if data.empty:
        raise ValueError(
            f"No historical data returned for {ticker}."
        )

    data = data.reset_index()

    required_columns = [
        "Date", "Open", "High",
        "Low", "Close", "Volume"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = data[required_columns].copy()
    data = data.dropna(subset=["Date", "Close"])
    data = data.sort_values("Date").reset_index(drop=True)

    if data.empty:
        raise ValueError("No usable stock data found.")

    return data
