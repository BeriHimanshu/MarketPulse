import logging
import io
import os

import azure.functions as func
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

from azure.identity import ManagedIdentityCredential
from azure.storage.blob import BlobServiceClient
from azure.core import MatchConditions


app = func.FunctionApp()

ACCOUNT_URL = os.environ["AZURE_STORAGE_ACCOUNT_URL"]

CONTAINER = os.environ.get(
    "AZURE_STORAGE_CONTAINER",
    "marketpulse-data"
)

TICKER = "MSFT"

NUMERIC_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


# ==========================================
# Market Trading Window
# ==========================================

def is_market_window():

    now = pd.Timestamp.now(tz="UTC")

    today = now.tz_convert(
        "America/New_York"
    ).date()

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=today,
        end_date=today
    )

    if schedule.empty:
        return False

    market_open = schedule.iloc[0]["market_open"]
    market_close = schedule.iloc[0]["market_close"]

    return (
        market_open <= now
        <= market_close + pd.Timedelta(minutes=30)
    )


# ==========================================
# Completed Candle Validation
# ==========================================

def completed_candles(data, interval):

    now = pd.Timestamp.now(tz="UTC")

    if interval == "5m":

        return data[
            data["Timestamp"]
            + pd.Timedelta(minutes=5) <= now
        ].copy()

    if interval == "1h":

        data = data.copy()

        data["SessionDate"] = (
            data["Timestamp"]
            .dt.tz_convert("America/New_York")
            .dt.strftime("%Y-%m-%d")
        )

        calendar = mcal.get_calendar("NASDAQ")

        schedule = calendar.schedule(
            start_date=data["SessionDate"].min(),
            end_date=data["SessionDate"].max()
        )

        schedule.index = schedule.index.strftime(
            "%Y-%m-%d"
        )

        data["MarketOpen"] = data["SessionDate"].map(
            schedule["market_open"]
        )

        data["MarketClose"] = data["SessionDate"].map(
            schedule["market_close"]
        )

        data["CandleEnd"] = (
            data["Timestamp"]
            + pd.Timedelta(hours=1)
        )

        # The final candle may be shorter than one hour.
        data["CandleEnd"] = data["CandleEnd"].where(
            data["CandleEnd"] <= data["MarketClose"],
            data["MarketClose"]
        )

        data = data[
            (data["Timestamp"] >= data["MarketOpen"])
            & (data["Timestamp"] < data["MarketClose"])
            & (data["CandleEnd"] <= now)
        ]

        return data.drop(
            columns=[
                "SessionDate",
                "MarketOpen",
                "MarketClose",
                "CandleEnd"
            ]
        )

    raise ValueError(f"Unsupported interval: {interval}")


# ==========================================
# Shared Market Data Ingestion
# ==========================================

def ingest_market_data(
    interval,
    filename,
    retention_days=None
):

    credential = ManagedIdentityCredential()

    service = BlobServiceClient(
        account_url=ACCOUNT_URL,
        credential=credential
    )

    blob = service.get_blob_client(
        container=CONTAINER,
        blob=filename
    )

    properties = blob.get_blob_properties()
    etag = properties.etag

    existing = pd.read_csv(
        io.BytesIO(
            blob.download_blob(
                etag=etag,
                match_condition=MatchConditions.IfNotModified
            ).readall()
        )
    )

    fresh = yf.Ticker(TICKER).history(
        period="5d",
        interval=interval,
        auto_adjust=True,
        prepost=False
    )

    if fresh.empty:
        raise ValueError(
            f"No market data received for {interval}."
        )

    fresh = fresh.reset_index().rename(
        columns={"Datetime": "Timestamp"}
    )

    fresh = fresh[
        ["Timestamp"] + NUMERIC_COLUMNS
    ].copy()

    fresh["Ticker"] = TICKER

    data = pd.concat(
        [existing, fresh],
        ignore_index=True
    )

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        utc=True,
        errors="coerce"
    )

    for column in NUMERIC_COLUMNS:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=["Timestamp"] + NUMERIC_COLUMNS
    )

    data = data[
        np.isfinite(data[NUMERIC_COLUMNS]).all(axis=1)
    ]

    data = data[
        (data["Close"] > 0)
        & (data["Volume"] >= 0)
        & (data["Ticker"] == TICKER)
    ]

    if data.empty:
        raise ValueError("No valid observations.")

    data = completed_candles(data, interval)

    # Apply retention only when explicitly configured.
    if retention_days is not None:

        now = pd.Timestamp.now(tz="UTC")

        cutoff = now - pd.Timedelta(
            days=retention_days
        )

        data = data[
            data["Timestamp"] >= cutoff
        ]

    data = (
        data.drop_duplicates(
            subset=["Ticker", "Timestamp"],
            keep="last"
        )
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    if data.empty:
        raise ValueError("No completed observations.")

    blob.upload_blob(
        data.to_csv(index=False).encode("utf-8"),
        overwrite=True,
        etag=etag,
        match_condition=MatchConditions.IfNotModified
    )

    logging.info(
        "Ingestion successful | Interval: %s | "
        "Records: %s | Latest: %s",
        interval,
        len(data),
        data["Timestamp"].max()
    )


# ==========================================
# Five-Minute Azure Function
# ==========================================

@app.timer_trigger(
    schedule="0 */5 * * * *",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True
)
def marketpulse_intraday(timer: func.TimerRequest):

    logging.info("Five-minute timer triggered.")

    if not is_market_window():

        logging.info(
            "Outside market window. Skipping."
        )

        return

    try:

        ingest_market_data(
            interval="5m",
            filename="MSFT_5min_data.csv",
            retention_days=30
        )

    except Exception:

        logging.exception(
            "Five-minute ingestion failed."
        )

        raise


# ==========================================
# Hourly Azure Function
# ==========================================

@app.timer_trigger(
    schedule="0 */15 * * * *",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True
)
def marketpulse_hourly(timer: func.TimerRequest):

    logging.info("Hourly ingestion timer triggered.")

    if not is_market_window():

        logging.info(
            "Outside market window. Skipping."
        )

        return

    try:

        ingest_market_data(
            interval="1h",
            filename="MSFT_hourly_data.csv"
        )

    except Exception:

        logging.exception(
            "Hourly ingestion failed."
        )

        raise
# ==========================================
# Daily Forecasting Automation
# ==========================================

import json

from urllib.request import Request, urlopen


def github_api(path, method="GET", payload=None):

    token = os.environ["GITHUB_PAT"]

    repository = os.environ["GITHUB_REPOSITORY"]

    url = (
        f"https://api.github.com/repos/"
        f"{repository}/{path}"
    )

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "MarketPulse-Azure-Functions"
    }

    body = None

    if payload is not None:

        body = json.dumps(payload).encode("utf-8")

    request = Request(
        url,
        data=body,
        headers=headers,
        method=method
    )

    with urlopen(request, timeout=30) as response:

        content = response.read()

        if content:
            return json.loads(content)

        return None


def forecast_already_exists(session_date):

    credential = ManagedIdentityCredential()

    service = BlobServiceClient(
        account_url=ACCOUNT_URL,
        credential=credential
    )

    blob = service.get_blob_client(
        container=CONTAINER,
        blob="prediction_history.csv"
    )

    history = pd.read_csv(
        io.BytesIO(
            blob.download_blob().readall()
        )
    )

    existing = history[
        (history["ticker"] == TICKER)
        & (
            history["latest_available_date"]
            .astype(str).str[:10]
            == session_date
        )
    ]

    return not existing.empty


@app.timer_trigger(
    schedule="0 */15 * * * *",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True
)
def marketpulse_daily(timer: func.TimerRequest):

    logging.info("Daily forecasting timer triggered.")

    try:

        now = pd.Timestamp.now(tz="UTC")

        today = now.tz_convert(
            "America/New_York"
        ).date()

        calendar = mcal.get_calendar("NASDAQ")

        schedule = calendar.schedule(
            start_date=today,
            end_date=today
        )

        if schedule.empty:

            logging.info("Non-trading day. Skipping.")
            return

        market_close = schedule.iloc[0]["market_close"]

        earliest = (
            market_close
            + pd.Timedelta(minutes=45)
        )

        latest = (
            market_close
            + pd.Timedelta(hours=4)
        )

        if not earliest <= now <= latest:

            logging.info(
                "Outside daily forecasting window."
            )

            return

        session_date = today.isoformat()

        if forecast_already_exists(session_date):

            logging.info(
                "Forecast already exists for %s.",
                session_date
            )

            return

        workflow = os.environ["GITHUB_WORKFLOW"]
        branch = os.environ.get("GITHUB_REF", "main")

        result = github_api(
            f"actions/workflows/{workflow}/runs"
            f"?branch={branch}&per_page=30"
        )

        runs = result.get("workflow_runs", [])

        active_statuses = {
            "queued",
            "in_progress",
            "requested",
            "waiting",
            "pending"
        }

        for run in runs:

            if run["status"] in active_statuses:

                logging.info(
                    "Forecasting workflow already active."
                )

                return

        recent_runs = [
            run for run in runs
            if pd.Timestamp(run["created_at"]) >= earliest
        ]

        if len(recent_runs) >= 3:

            logging.warning(
                "Daily forecasting retry limit reached."
            )

            return

        if recent_runs:

            last_run = max(
                recent_runs,
                key=lambda run: run["created_at"]
            )

            last_created = pd.Timestamp(
                last_run["created_at"]
            )

            if now - last_created < pd.Timedelta(minutes=30):

                logging.info(
                    "Waiting before another dispatch."
                )

                return

        github_api(
            f"actions/workflows/{workflow}/dispatches",
            method="POST",
            payload={"ref": branch}
        )

        logging.info(
            "Daily forecasting workflow dispatched for %s.",
            session_date
        )

    except Exception:

        logging.exception(
            "Daily forecasting automation failed."
        )

        raise