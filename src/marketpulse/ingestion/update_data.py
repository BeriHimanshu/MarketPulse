
"""Incrementally update MarketPulse historical stock data."""

from pathlib import Path
import pandas as pd

from marketpulse.ingestion.fetch_data import fetch_stock_data

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_PATH = BASE_DIR / "data" / "MSFT_stock_data.csv"


def normalize_dates(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    data["Date"] = pd.to_datetime(
        data["Date"].astype(str).str[:10],
        format="%Y-%m-%d"
    ).dt.strftime("%Y-%m-%d")

    return data


def update_stock_data(
    ticker: str = "MSFT",
    period: str = "5d",
) -> pd.DataFrame:

    new_data = normalize_dates(
        fetch_stock_data(ticker=ticker, period=period)
    )

    if DATA_PATH.exists():
        existing_data = normalize_dates(
            pd.read_csv(DATA_PATH)
        )

        combined_data = pd.concat(
            [existing_data, new_data],
            ignore_index=True,
        )
    else:
        combined_data = new_data

    combined_data = (
        combined_data
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined_data.to_csv(DATA_PATH, index=False)

    print("\nMarketPulse data update completed!")
    print(f"Ticker: {ticker}")
    print(f"New records fetched: {len(new_data)}")
    print(f"Total records: {len(combined_data)}")
    print(f"Latest trading date: {combined_data['Date'].iloc[-1]}")
    print(f"Saved to: {DATA_PATH}")

    return combined_data


if __name__ == "__main__":
    update_stock_data()
