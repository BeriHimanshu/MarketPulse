import pandas as pd
import pytest

from fastapi.testclient import TestClient
from marketpulse.api.main import app
from marketpulse.api import main as api

client = TestClient(app)


# ==========================================
# Test Fixtures
# ==========================================

@pytest.fixture
def local_mode(monkeypatch):

    monkeypatch.setenv(
        "MARKETPULSE_DATA_SOURCE",
        "local"
    )


@pytest.fixture
def azure_mode(monkeypatch):

    monkeypatch.setenv(
        "MARKETPULSE_DATA_SOURCE",
        "azure"
    )

    datasets = {

        "prediction_history.csv": pd.DataFrame([
            {
                "prediction_timestamp_utc":
                    "2026-12-05T15:33:12+00:00",
                "ticker": "MSFT",
                "latest_available_date": "2026-12-04",
                "actual_latest_close": 450.00,
                "predicted_next_day_return_pct": 1.06,
                "predicted_next_day_close": 454.77,
                "lookback_days": 60,
                "model": "Tuned LSTM + XGBoost Ensemble"
            }
        ]),

        "MSFT_hourly_data.csv": pd.DataFrame([
            {
                "Timestamp": "2026-12-04T19:30:00+00:00",
                "Ticker": "MSFT",
                "Open": 445.00,
                "High": 448.50,
                "Low": 444.50,
                "Close": 447.09,
                "Volume": 2100000
            },
            {
                "Timestamp": "2026-12-04T20:30:00+00:00",
                "Ticker": "MSFT",
                "Open": 447.09,
                "High": 450.79,
                "Low": 446.78,
                "Close": 450.02,
                "Volume": 3257420
            }
        ]),

        "MSFT_5min_data.csv": pd.DataFrame([
            {
                "Timestamp": "2026-12-07T20:50:00+00:00",
                "Ticker": "MSFT",
                "Open": 457.20,
                "High": 458.00,
                "Low": 457.00,
                "Close": 457.81,
                "Volume": 850000
            },
            {
                "Timestamp": "2026-12-07T20:55:00+00:00",
                "Ticker": "MSFT",
                "Open": 457.81,
                "High": 458.84,
                "Low": 457.50,
                "Close": 458.72,
                "Volume": 1150030
            }
        ]),

        "MSFT_stock_data.csv": pd.DataFrame([
            {
                "Date": "2026-12-04",
                "Open": 465.00,
                "High": 466.00,
                "Low": 449.00,
                "Close": 450.00,
                "Volume": 25000000
            },
            {
                "Date": "2026-12-07",
                "Open": 451.00,
                "High": 459.00,
                "Low": 449.50,
                "Close": 458.57,
                "Volume": 28000000
            }
        ]),

        "prediction_daily_metrics.csv": pd.DataFrame([
            {
                "evaluation_status": "Evaluated",
                "absolute_error": 0.44,
                "percentage_error": 0.0923,
                "direction_correct": True
            },
            {
                "evaluation_status": "Pending",
                "absolute_error": None,
                "percentage_error": None,
                "direction_correct": None
            }
        ])
    }

    def mock_read_csv(filename):

        return datasets[filename].copy()

    monkeypatch.setattr(
        api,
        "read_csv_from_azure",
        mock_read_csv
    )


# ==========================================
# Test 1: Local Health Endpoint
# ==========================================

def test_health_endpoint(local_mode):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "MarketPulse"
    assert data["version"] == "2.2.0"
    assert data["data_source"] == "local"


# ==========================================
# Test 2: Local Ensemble Prediction
# ==========================================

def test_prediction_endpoint(local_mode):

    response = client.get("/predict")

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"

    assert data["model"] == (
        "Tuned LSTM + XGBoost Ensemble"
    )

    assert isinstance(
        data["latest_available_close"],
        float
    )

    assert isinstance(
        data["predicted_next_day_close"],
        float
    )

    assert isinstance(
        data["predicted_next_day_return_pct"],
        float
    )

    assert data["lookback_days"] == 60

    assert data["predicted_next_day_close"] > 0

    assert data["lstm_predicted_close"] > 0

    assert data["xgboost_predicted_close"] > 0

    assert data["lstm_weight"] == 0.50

    assert data["xgboost_weight"] == 0.50

    assert abs(
        data["lstm_weight"]
        + data["xgboost_weight"] - 1.0
    ) < 0.000001

    expected_close = (
        data["lstm_predicted_close"]
        * data["lstm_weight"]
        +
        data["xgboost_predicted_close"]
        * data["xgboost_weight"]
    )

    assert abs(
        data["predicted_next_day_close"]
        - expected_close
    ) <= 0.02

    assert data["data_source"] == "local"

    assert data["forecast_source"] == "on_demand_test"


# ==========================================
# Test 3: Azure Health Endpoint
# ==========================================

def test_azure_health_endpoint(azure_mode):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["version"] == "2.2.0"

    assert data["data_source"] == "azure"


# ==========================================
# Test 4: Azure Stored Prediction
# ==========================================

def test_azure_prediction_endpoint(azure_mode):

    response = client.get("/predict")

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"

    assert data["latest_available_close"] == 450.00

    assert data["predicted_next_day_close"] == 454.77

    assert data["lookback_days"] == 60

    assert data["forecast_source"] == "stored"

    assert data["data_source"] == "azure"


# ==========================================
# Test 5: Default Hourly Market Data
# ==========================================

def test_azure_market_endpoint(azure_mode):

    response = client.get("/market/latest")

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"

    assert data["interval"] == "1h"

    assert data["close"] == pytest.approx(450.02)

    assert data["volume"] == 3257420

    assert data["data_source"] == "azure"


# ==========================================
# Test 6: Azure Prediction Metrics
# ==========================================

def test_azure_metrics_endpoint(azure_mode):

    response = client.get("/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["total_daily_forecasts"] == 2

    assert data["evaluated_forecasts"] == 1

    assert data["pending_forecasts"] == 1

    assert data["mae"] == pytest.approx(0.44)

    assert data["mape_pct"] == pytest.approx(0.0923)

    assert data["directional_accuracy_pct"] == 100.0

    assert data["data_source"] == "azure"


# ==========================================
# Test 7: Azure Storage Failure Handling
# ==========================================

@pytest.mark.parametrize(
    "endpoint",
    [
        "/predict",
        "/market/latest",
        "/metrics",
        "/market/latest?interval=5m",
        "/market/history?interval=5m",
        "/market/history?interval=1h",
        "/market/history?interval=1d"
    ]
)
def test_azure_storage_failure(monkeypatch, endpoint):

    monkeypatch.setenv(
        "MARKETPULSE_DATA_SOURCE",
        "azure"
    )

    def mock_storage_failure(filename):

        raise RuntimeError(
            "Simulated storage failure"
        )

    monkeypatch.setattr(
        api,
        "read_csv_from_azure",
        mock_storage_failure
    )

    response = client.get(endpoint)

    assert response.status_code == 503

    assert "detail" in response.json()


# ==========================================
# Test 8: Five-Minute Market Data
# ==========================================

def test_azure_five_minute_market_endpoint(azure_mode):

    response = client.get(
        "/market/latest?interval=5m"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"

    assert data["interval"] == "5m"

    assert data["close"] == pytest.approx(458.72)

    assert data["open"] == pytest.approx(457.81)

    assert data["high"] == pytest.approx(458.84)

    assert data["low"] == pytest.approx(457.50)

    assert data["volume"] == 1150030

    assert pd.Timestamp(data["timestamp_utc"]) == (
        pd.Timestamp("2026-12-07T20:55:00+00:00")
    )

    assert data["data_source"] == "azure"


# ==========================================
# Test 9: Explicit Hourly Market Data
# ==========================================

def test_azure_hourly_market_endpoint(azure_mode):

    response = client.get(
        "/market/latest?interval=1h"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["interval"] == "1h"

    assert data["close"] == pytest.approx(450.02)

    assert data["volume"] == 3257420


# ==========================================
# Test 10: Historical Market Data
# ==========================================

@pytest.mark.parametrize(
    "interval, expected_close",
    [
        ("5m", 458.72),
        ("1h", 450.02),
        ("1d", 458.57)
    ]
)
def test_azure_market_history(
    azure_mode,
    interval,
    expected_close
):

    response = client.get(
        f"/market/history?interval={interval}&limit=2"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"

    assert data["interval"] == interval

    assert data["data_source"] == "azure"

    assert data["count"] == 2

    assert len(data["records"]) == 2

    records = data["records"]

    assert records[-1]["close"] == pytest.approx(
        expected_close
    )

    timestamps = [
        pd.Timestamp(record["timestamp_utc"])
        for record in records
    ]

    assert timestamps == sorted(timestamps)

    if interval == "1d":

        assert records[-1]["trading_date"] == (
            "2026-12-07"
        )


# ==========================================
# Test 11: Historical Record Limit
# ==========================================

@pytest.mark.parametrize(
    "interval",
    ["5m", "1h", "1d"]
)
def test_market_history_limit(azure_mode, interval):

    response = client.get(
        f"/market/history?interval={interval}&limit=1"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 1

    assert len(data["records"]) == 1


# ==========================================
# Test 12: Invalid Interval Validation
# ==========================================

@pytest.mark.parametrize(
    "endpoint",
    [
        "/market/latest?interval=10m",
        "/market/history?interval=10m"
    ]
)
def test_invalid_market_interval(azure_mode, endpoint):

    response = client.get(endpoint)

    assert response.status_code == 422

    assert "detail" in response.json()


# ==========================================
# Test 13: Invalid Historical Record Limit
# ==========================================

def test_invalid_history_limit(azure_mode):

    response = client.get(
        "/market/history?interval=5m&limit=-1"
    )

    assert response.status_code == 422


# ==========================================
# Test 14: Frontend Homepage
# ==========================================

def test_frontend_homepage():

    response = client.get("/")

    assert response.status_code == 200

    assert "text/html" in response.headers["content-type"]

    assert "MarketPulse" in response.text

    assert "stock-chart" in response.text

    assert 'data-interval="5m"' in response.text

    assert 'data-interval="1h"' in response.text

    assert 'data-interval="1d"' in response.text


# ==========================================
# Test 15: Frontend Static Files
# ==========================================

@pytest.mark.parametrize(
    "endpoint, expected_content",
    [
        (
            "/static/style.css",
            ".interval-selector"
        ),
        (
            "/static/script.js",
            "CHART_INTERVALS"
        )
    ]
)
def test_frontend_static_files(
    endpoint,
    expected_content
):

    response = client.get(endpoint)

    assert response.status_code == 200

    assert expected_content in response.text