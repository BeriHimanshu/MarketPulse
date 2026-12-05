from fastapi.testclient import TestClient

from marketpulse.api.main import app

client = TestClient(app)


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "MarketPulse"
    assert data["version"] == "2.0.0"


def test_prediction_endpoint():

    response = client.get("/predict")

    assert response.status_code == 200

    data = response.json()

    assert data["ticker"] == "MSFT"

    assert data["model"] == (
        "Tuned LSTM + XGBoost Ensemble"
    )

    assert isinstance(
        data["latest_available_close"], float
    )

    assert isinstance(
        data["predicted_next_day_close"], float
    )

    assert isinstance(
        data["predicted_next_day_return_pct"], float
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
        data["lstm_predicted_close"] * data["lstm_weight"]
        + data["xgboost_predicted_close"] * data["xgboost_weight"]
    )

    assert abs(
        data["predicted_next_day_close"] - expected_close
    ) <= 0.02
