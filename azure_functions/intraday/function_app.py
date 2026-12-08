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
    "AZURE_STORAGE_CONTAINER", "marketpulse-data"
)
FILENAME = "MSFT_5min_data.csv"
TICKER = "MSFT"


def is_market_window():
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/New_York").date()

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


@app.timer_trigger(
    schedule="0 */5 * * * *",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True
)
def marketpulse_intraday(timer: func.TimerRequest):

    logging.info("MarketPulse timer triggered.")

    if not is_market_window():
        logging.info("Outside market window. Skipping.")
        return

    try:
        credential = ManagedIdentityCredential()

        service = BlobServiceClient(
            account_url=ACCOUNT_URL,
            credential=credential
        )

        blob = service.get_blob_client(
            container=CONTAINER,
            blob=FILENAME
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
            interval="5m",
            auto_adjust=True,
            prepost=False
        )

        if fresh.empty:
            raise ValueError("No market data received.")

        fresh = fresh.reset_index().rename(
            columns={"Datetime": "Timestamp"}
        )

        numeric_columns = [
            "Open", "High", "Low", "Close", "Volume"
        ]

        fresh = fresh[
            ["Timestamp"] + numeric_columns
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

        for column in numeric_columns:
            data[column] = pd.to_numeric(
                data[column], errors="coerce"
            )

        data = data.dropna(
            subset=["Timestamp"] + numeric_columns
        )

        data = data[
            np.isfinite(data[numeric_columns]).all(axis=1)
        ]

        data = data[
            (data["Close"] > 0)
            & (data["Volume"] >= 0)
            & (data["Ticker"] == TICKER)
        ]

        now = pd.Timestamp.now(tz="UTC")

        data = data[
            data["Timestamp"] + pd.Timedelta(minutes=5)
            <= now
        ]

        cutoff = now - pd.Timedelta(days=30)

        data = data[data["Timestamp"] >= cutoff]

        data = (
            data.drop_duplicates(
                subset=["Ticker", "Timestamp"],
                keep="last"
            )
            .sort_values("Timestamp")
            .reset_index(drop=True)
        )

        if data.empty:
            raise ValueError("No valid observations.")

        blob.upload_blob(
            data.to_csv(index=False).encode("utf-8"),
            overwrite=True,
            etag=etag,
            match_condition=MatchConditions.IfNotModified
        )

        logging.info(
            "Ingestion successful. Records: %s | Latest: %s",
            len(data),
            data["Timestamp"].max()
        )

    except Exception:
        logging.exception("MarketPulse ingestion failed.")
        raise
