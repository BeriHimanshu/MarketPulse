
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from marketpulse.api.main import app
from marketpulse.api import main as api

client = TestClient(app)


@pytest.fixture
def local_mode(monkeypatch):
    monkeypatch.setenv("MARKETPULSE_DATA_SOURCE", "local")


@pytest.fixture
def azure_mode(monkeypatch):
    monkeypatch.setenv("MARKETPULSE_DATA_SOURCE", "azure")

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
                "Timestamp": "2026-12-04T20:30:00+00:00",
                "Ticker": "MSFT",
                "Open": 447.09,
                "High": 450.79,
                "Low": 446.78,
                "Close": 450.02,
                "Volume": 3257420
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


# Test 1: Local health endpoint

def test_health_endpoint(local_mode):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "MarketPulse"
    assert data["version"] == "2.1.0"
    assert data["data_source"] == "local"


# Test 2: Local ensemble prediction

def test_prediction_endpoint(local_mode):

    response = client.get("/predict")

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"
    assert data["model"] == "Tuned LSTM + XGBoost Ensemble"

    assert isinstance(data["latest_available_close"], float)
    assert isinstance(data["predicted_next_day_close"], float)
    assert isinstance(data["predicted_next_day_return_pct"], float)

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
        data["lstm_predicted_close"] * data["lstm_weight"]
        + data["xgboost_predicted_close"] * data["xgboost_weight"]
    )

    assert abs(
        data["predicted_next_day_close"] - expected_close
    ) <= 0.02

    assert data["data_source"] == "local"
    assert data["forecast_source"] == "on_demand_test"


# Test 3: Azure health endpoint

def test_azure_health_endpoint(azure_mode):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["version"] == "2.1.0"
    assert data["data_source"] == "azure"


# Test 4: Azure stored prediction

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


# Test 5: Azure market data

def test_azure_market_endpoint(azure_mode):

    response = client.get("/market/latest")

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"
    assert data["close"] == 450.02
    assert data["volume"] == 3257420
    assert data["data_source"] == "azure"


# Test 6: Azure prediction metrics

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


# Test 7: Azure storage failure handling

@pytest.mark.parametrize(
    "endpoint",
    ["/predict", "/market/latest", "/metrics"]
)
def test_azure_storage_failure(monkeypatch, endpoint):

    monkeypatch.setenv("MARKETPULSE_DATA_SOURCE", "azure")

    def mock_storage_failure(filename):
        raise RuntimeError("Simulated storage failure")

    monkeypatch.setattr(
        api,
        "read_csv_from_azure",
        mock_storage_failure
    )

    response = client.get(endpoint)

    assert response.status_code == 503
    assert "detail" in response.json()