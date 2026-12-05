"""Centralized MarketPulse automation pipeline."""

import argparse
import os
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

from azure.storage.blob import BlobServiceClient

from marketpulse.ingestion.update_data import (
    update_stock_data,
)

from marketpulse.ingestion.fetch_hourly_data import (
    fetch_hourly_data,
)

from marketpulse.api.main import (
    generate_prediction,
    save_prediction,
)

import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"

DAILY_PATH = DATA_DIR / "MSFT_stock_data.csv"
HISTORY_PATH = DATA_DIR / "prediction_history.csv"

CONTAINER_NAME = "marketpulse-data"

UPLOAD_FILES = [
    "MSFT_stock_data.csv",
    "MSFT_hourly_data.csv",
    "prediction_history.csv",
    "prediction_daily_metrics.csv",
]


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


def upload_to_azure():

    connection_string = os.environ.get(
        "AZURE_STORAGE_CONNECTION_STRING"
    )

    if not connection_string:
        raise RuntimeError(
            "Azure connection string is not configured."
        )

    service = BlobServiceClient.from_connection_string(
        connection_string
    )

    container = service.get_container_client(
        CONTAINER_NAME
    )

    for filename in UPLOAD_FILES:

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(str(path))

        with path.open("rb") as file:

            container.upload_blob(
                name=filename,
                data=file,
                overwrite=True,
            )

        print(f"Uploaded: {filename}")


def run_pipeline(upload=False):

    print("\n" + "=" * 55)
    print("MARKETPULSE AUTOMATION PIPELINE")
    print("=" * 55)

    latest_session, target_date, target_open = (
        get_trading_sessions()
    )

    print(f"Latest completed session: {latest_session}")
    print(f"Next forecast target: {target_date}")

    print("\n[1/5] Updating historical data")

    update_stock_data()

    latest_data_date = remove_incomplete_daily_data(
        latest_session
    )

    print(f"Latest available data: {latest_data_date}")

    print("\n[2/5] Updating hourly data")

    fetch_hourly_data()

    print("\n[3/5] Generating ensemble forecast")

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

    print("\n[4/5] Evaluating previous predictions")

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

    print("\n[5/5] Azure Blob Storage synchronization")

    if upload:
        upload_to_azure()
    else:
        print("Azure upload disabled for local testing.")

    print("\n" + "=" * 55)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload updated datasets to Azure Blob Storage.",
    )

    args = parser.parse_args()

    run_pipeline(upload=args.upload)