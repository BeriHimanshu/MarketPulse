
"""Azure Blob Storage utilities for MarketPulse."""

import os
import tempfile
from pathlib import Path
from functools import lru_cache
from io import BytesIO

import pandas as pd

from azure.identity import (
    AzureCliCredential,
    ManagedIdentityCredential,
)
from azure.storage.blob import BlobServiceClient


BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"

CONTAINER_NAME = os.getenv(
    "AZURE_STORAGE_CONTAINER",
    "marketpulse-data",
)


# ==========================================
# Approved MarketPulse Datasets
# ==========================================

DATA_FILES = (
    "MSFT_stock_data.csv",
    "MSFT_hourly_data.csv",
    "prediction_history.csv",
    "prediction_daily_metrics.csv",
)

INTRADAY_FILES = (
    "MSFT_5min_data.csv",
)

ALL_DATA_FILES = DATA_FILES + INTRADAY_FILES


# ==========================================
# Azure Authentication
# ==========================================

@lru_cache(maxsize=1)
def get_container_client():
    """Create and reuse the Azure container client."""

    auth_mode = os.getenv(
        "AZURE_STORAGE_AUTH_MODE",
        "connection_string",
    ).strip().lower()

    if auth_mode == "connection_string":

        connection_string = os.getenv(
            "AZURE_STORAGE_CONNECTION_STRING"
        )

        if not connection_string:
            raise RuntimeError(
                "Azure storage connection string is not configured."
            )

        service = BlobServiceClient.from_connection_string(
            connection_string
        )

    elif auth_mode in ("azure_cli", "managed_identity"):

        account_url = os.getenv(
            "AZURE_STORAGE_ACCOUNT_URL"
        )

        if not account_url:
            raise RuntimeError(
                "Azure storage account URL is not configured."
            )

        if auth_mode == "azure_cli":
            credential = AzureCliCredential()

        else:
            credential = ManagedIdentityCredential()

        service = BlobServiceClient(
            account_url=account_url,
            credential=credential,
        )

    else:
        raise ValueError(
            f"Unsupported storage authentication mode: {auth_mode}"
        )

    return service.get_container_client(CONTAINER_NAME)


# ==========================================
# Dataset Validation
# ==========================================

def validate_filename(filename):
    """Allow only approved MarketPulse datasets."""

    if filename not in ALL_DATA_FILES:
        raise ValueError(
            f"Unsupported dataset: {filename}"
        )


# ==========================================
# Read Cloud Dataset
# ==========================================

def read_csv_from_azure(filename):
    """Read a cloud CSV directly into a DataFrame."""

    validate_filename(filename)

    container = get_container_client()

    blob = container.get_blob_client(filename)

    content = blob.download_blob().readall()

    return pd.read_csv(BytesIO(content))


# ==========================================
# Download Individual Dataset
# ==========================================

def download_file(filename):
    """Download a cloud dataset to local storage."""

    validate_filename(filename)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    container = get_container_client()

    blob = container.get_blob_client(filename)

    destination = DATA_DIR / filename

    content = blob.download_blob().readall()

    # Use a temporary file to avoid incomplete CSV writes.
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=DATA_DIR,
            delete=False,
        ) as temporary_file:

            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        os.replace(temporary_path, destination)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

    print(f"Downloaded: {filename}")

    return destination


# ==========================================
# Upload Individual Dataset
# ==========================================

def upload_file(filename):
    """Upload a local dataset to Azure Blob Storage."""

    validate_filename(filename)

    source = DATA_DIR / filename

    if not source.exists():
        raise FileNotFoundError(str(source))

    container = get_container_client()

    with source.open("rb") as file:

        container.upload_blob(
            name=filename,
            data=file,
            overwrite=True,
        )

    print(f"Uploaded: {filename}")


# ==========================================
# Main Pipeline Dataset Synchronization
# ==========================================

def download_all_datasets():
    """Restore persistent main pipeline datasets."""

    for filename in DATA_FILES:
        download_file(filename)


def upload_all_datasets():
    """Synchronize updated main pipeline datasets."""

    for filename in DATA_FILES:
        upload_file(filename)


# ==========================================
# List All Cloud Datasets
# ==========================================

def list_datasets():
    """List available MarketPulse cloud datasets."""

    container = get_container_client()

    return [
        {
            "filename": blob.name,
            "size_bytes": blob.size,
        }
        for blob in container.list_blobs()
        if blob.name in ALL_DATA_FILES
    ]
