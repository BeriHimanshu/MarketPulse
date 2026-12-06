
"""MarketPulse automated five-minute data pipeline."""

import argparse

import pandas as pd
import pandas_market_calendars as mcal

from marketpulse.storage.azure_blob import (
    download_file,
    upload_file,
)

from marketpulse.ingestion.fetch_5min_data import (
    fetch_5min_data,
    DATA_PATH,
)


FILENAME = "MSFT_5min_data.csv"


def is_market_window():

    now = pd.Timestamp.now(tz="UTC")

    today = now.tz_convert(
        "America/New_York"
    ).date()

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=today,
        end_date=today,
    )

    if schedule.empty:
        return False

    market_open = schedule.iloc[0]["market_open"]

    market_close = schedule.iloc[0]["market_close"]

    return (
        market_open
        <= now
        <= market_close + pd.Timedelta(minutes=30)
    )


def run_intraday_pipeline(force=False):

    print("\nMarketPulse Intraday Pipeline")
    print("-----------------------------")

    if not force and not is_market_window():

        print("Outside market update window.")
        print("Skipping five-minute ingestion.")

        return

    # Restore the existing cloud dataset.
    download_file(FILENAME)

    # Fetch and merge five-minute observations.
    data = fetch_5min_data()

    # Retain the most recent 30 calendar days.
    cutoff = (
        pd.Timestamp.now(tz="UTC")
        - pd.Timedelta(days=30)
    )

    data = data[data["Timestamp"] >= cutoff].copy()

    if data.empty:
        raise ValueError(
            "No recent intraday observations available."
        )

    temporary_path = DATA_PATH.with_suffix(".tmp")

    data.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(DATA_PATH)

    # Synchronize only the five-minute dataset.
    upload_file(FILENAME)

    print("\nIntraday pipeline completed successfully.")
    print(f"Total retained records: {len(data)}")
    print(f"Latest timestamp: {data['Timestamp'].iloc[-1]}")
    print(f"Latest price: ${data['Close'].iloc[-1]:.2f}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true",
        help="Run ingestion outside normal market hours.",
    )

    args = parser.parse_args()

    run_intraday_pipeline(force=args.force)
