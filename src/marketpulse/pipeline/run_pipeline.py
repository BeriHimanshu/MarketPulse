"""Centralized MarketPulse daily forecasting pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

from marketpulse.storage.azure_blob import (
    download_file,
    upload_file,
)

from marketpulse.ingestion.update_data import (
    update_stock_data,
)

from marketpulse.api.main import (
    generate_prediction,
    save_prediction,
)


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"

DAILY_PATH = DATA_DIR / "MSFT_stock_data.csv"
HISTORY_PATH = DATA_DIR / "prediction_history.csv"


# Daily forecasting pipeline owns only these datasets.
# Hourly and five-minute datasets are managed separately.

DAILY_FILES = (
    "MSFT_stock_data.csv",
    "prediction_history.csv",
    "prediction_daily_metrics.csv",
)


def get_trading_sessions():

    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/New_York").date()

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=today - pd.Timedelta(days=30),
        end_date=today + pd.Timedelta(days=30),
    )

    completed = schedule[
        schedule["market_close"]
        + pd.Timedelta(minutes=30) <= now
    ]

    if completed.empty:
        raise ValueError(
            "No completed trading sessions found."
        )

    latest_session = completed.index[-1]

    future_sessions = schedule[
        schedule.index > latest_session
    ]

    next_session = future_sessions.iloc[0]

    return (
        latest_session.date().isoformat(),
        future_sessions.index[0].date().isoformat(),
        next_session["market_open"],
    )


def remove_incomplete_daily_data(latest_date):

    data = pd.read_csv(DAILY_PATH)

    data["Date"] = pd.to_datetime(
        data["Date"].astype(str).str[:10],
        format="%Y-%m-%d",
    ).dt.strftime("%Y-%m-%d")

    data = data[
        data["Date"] <= latest_date
    ].copy()

    data = (
        data.drop_duplicates(subset=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if data.empty:
        raise ValueError("No completed daily data.")

    data.to_csv(DAILY_PATH, index=False)

    return data["Date"].iloc[-1]


def prediction_exists(ticker, latest_date):

    if not HISTORY_PATH.exists():
        return False

    if HISTORY_PATH.stat().st_size == 0:
        return False

    history = pd.read_csv(HISTORY_PATH)

    existing = history[
        (history["ticker"] == ticker)
        & (
            history["latest_available_date"]
            == latest_date
        )
    ]

    return not existing.empty


def run_pipeline(upload=False, download=False):

    print("\n" + "=" * 55)
    print("MARKETPULSE DAILY FORECASTING PIPELINE")
    print("=" * 55)

    # Prevent uploading stale local datasets.
    if upload and not download:
        raise ValueError(
            "Cloud uploads require --download "
            "to restore the latest cloud datasets."
        )

    # Restore only daily forecasting datasets.
    if download:

        print("\n[0/4] Restoring daily datasets from Azure")

        for filename in DAILY_FILES:
            download_file(filename)

    else:

        print("\n[0/4] Using existing local datasets")

    latest_session, target_date, target_open = (
        get_trading_sessions()
    )

    print(f"Latest completed session: {latest_session}")
    print(f"Next forecast target: {target_date}")

    # Step 1: Update historical daily data.
    print("\n[1/4] Updating historical daily data")

    update_stock_data()

    latest_data_date = remove_incomplete_daily_data(
        latest_session
    )

    print(f"Latest available data: {latest_data_date}")

    # Step 2: Generate ensemble forecast.
    print("\n[2/4] Generating ensemble forecast")

    if latest_data_date != latest_session:

        print(
            "Forecast skipped: latest completed "
            "session data is not available."
        )

    elif prediction_exists("MSFT", latest_data_date):

        print(
            "Forecast already exists for "
            f"{latest_data_date}. Skipping duplicate."
        )

    elif pd.Timestamp.now(tz="UTC") >= target_open:

        print(
            "Forecast skipped: target trading "
            "session has already opened."
        )

    else:

        record, details = generate_prediction()

        if record["latest_available_date"] != latest_session:

            raise ValueError(
                "Forecast features do not match "
                "the latest completed trading session."
            )

        if pd.Timestamp.now(tz="UTC") >= target_open:

            raise ValueError(
                "Forecast generation exceeded the cutoff."
            )

        save_prediction(record)

        print(f"Ticker: {record['ticker']}")
        print(f"Forecast target: {target_date}")

        print(
            "Latest close: "
            f"${record['actual_latest_close']:.2f}"
        )

        print(
            "Predicted close: "
            f"${record['predicted_next_day_close']:.2f}"
        )

        print(f"Model: {record['model']}")
        print("Prediction saved successfully.")

    # Step 3: Evaluate previous predictions.
    print("\n[3/4] Evaluating previous predictions")

    if HISTORY_PATH.exists():

        subprocess.run(
            [
                sys.executable,
                "-m",
                "marketpulse.models.evaluate_predictions",
            ],
            cwd=BASE_DIR,
            check=True,
        )

    else:

        print("No prediction history to evaluate.")

    # Step 4: Synchronize only daily datasets.
    print("\n[4/4] Azure Blob Storage synchronization")

    if upload:

        for filename in DAILY_FILES:
            upload_file(filename)

    else:

        print("Azure upload disabled for local testing.")

    print("\n" + "=" * 55)
    print("DAILY PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MarketPulse daily forecasting pipeline."
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="Restore daily datasets from Azure Blob Storage.",
    )

    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload updated daily datasets to Azure.",
    )

    args = parser.parse_args()

    run_pipeline(
        upload=args.upload,
        download=args.download,
    )