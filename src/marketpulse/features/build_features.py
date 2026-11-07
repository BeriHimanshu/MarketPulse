from pathlib import Path

import pandas as pd
import numpy as np


def build_features(data: pd.DataFrame) -> pd.DataFrame:

    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"], utc=True)
    data = data.sort_values("Date").reset_index(drop=True)

    data["SMA_20"] = data["Close"].rolling(window=20).mean()

    delta = data["Close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(window=14).mean()
    avg_loss = losses.rolling(window=14).mean()

    rs = avg_gain / avg_loss
    data["RSI"] = 100 - (100 / (1 + rs))

    ema_12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = data["Close"].ewm(span=26, adjust=False).mean()

    data["MACD"] = ema_12 - ema_26
        # Scale-independent features
    data["Daily_Return"] = data["Close"].pct_change()

    data["Open_Close_Ratio"] = (
        data["Open"] / data["Close"] - 1
    )

    data["High_Close_Ratio"] = (
        data["High"] / data["Close"] - 1
    )

    data["Low_Close_Ratio"] = (
        data["Low"] / data["Close"] - 1
    )

    data["SMA_20_Ratio"] = (
        data["Close"] / data["SMA_20"] - 1
    )

    data["MACD_Ratio"] = (
        data["MACD"] / data["Close"]
    )

    data["Volume_Log"] = np.log1p(data["Volume"])
    data = data.dropna().reset_index(drop=True)

    return data


def main():
    input_path = Path("data/MSFT_stock_data.csv")
    output_path = Path("data/MSFT_features.csv")

    stock_data = pd.read_csv(input_path)
    featured_data = build_features(stock_data)

    featured_data.to_csv(output_path, index=False)

    print(f"Features saved successfully: {output_path}")
    print(f"Total records: {len(featured_data)}")
    print("\nColumns:")
    print(featured_data.columns.tolist())
    print("\nFirst 5 rows:")
    print(featured_data.head())


if __name__ == "__main__":
    main()