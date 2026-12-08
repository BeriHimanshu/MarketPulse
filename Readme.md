# MarketPulse — Near-Real-Time Stock Forecasting & Analytics Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Microsoft Azure](https://img.shields.io/badge/Microsoft-Azure-0078D4)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Power BI](https://img.shields.io/badge/Power-BI-F2C811)
![GitHub Actions](https://img.shields.io/badge/GitHub-Actions-2088FF)

## Project Overview

MarketPulse is a cloud-based, near-real-time stock forecasting and financial analytics platform developed as a graduate capstone project at the New Jersey Institute of Technology (NJIT).

The platform combines machine learning, automated data engineering pipelines, cloud computing, REST API development, and business intelligence to provide an integrated solution for stock market analysis and forecasting.

MarketPulse currently focuses on Microsoft Corporation (MSFT) stock and uses an ensemble of Long Short-Term Memory (LSTM) and XGBoost models to predict the next trading session's closing price.

The application is containerized using Docker and deployed on Microsoft Azure App Service, with automated data processing and continuous integration and deployment through GitHub Actions.

---

## Live Application

| Resource | Link |
|---|---|
| MarketPulse Dashboard | [Launch Application](https://marketpulse-api.azurewebsites.net/) |
| REST API Documentation | [Swagger UI](https://marketpulse-api.azurewebsites.net/docs) |
| API Health Status | [Health Endpoint](https://marketpulse-api.azurewebsites.net/health) |
| Stock Market Data | [Latest Market Data](https://marketpulse-api.azurewebsites.net/market/latest?interval=5m) |
| Stock Prediction | [Prediction Endpoint](https://marketpulse-api.azurewebsites.net/predict) |
| Model Performance | [Evaluation Metrics](https://marketpulse-api.azurewebsites.net/metrics) |
| Power BI Dashboard | [Analytics Dashboard](https://app.powerbi.com/groups/me/reports/e3b2120c-2ada-4e76-a50a-115ef49c3edc/104d92ccf198355d7b3b?experience=power-bi) |

The Power BI dashboard may require organizational authentication and appropriate access permissions.

---

## Project Objectives

- Develop an end-to-end stock forecasting and analytics platform.
- Automate financial market data collection and preprocessing.
- Apply machine learning and deep learning techniques to financial time-series forecasting.
- Implement an ensemble model combining LSTM and XGBoost.
- Evaluate predicted stock prices against actual market prices.
- Deploy a scalable, containerized application using Microsoft Azure.
- Implement automated CI/CD and scheduled data pipelines.
- Present financial insights through an interactive web dashboard and Power BI.

---

## Key Features

### 1. Automated Market Data Collection

- Microsoft stock market data collected using Yahoo Finance.
- Five-minute, hourly, and daily historical market data.
- Automated data ingestion through GitHub Actions.
- Market calendar awareness for trading sessions and holidays.
- Duplicate removal and timestamp normalization.
- Persistent dataset storage using Azure Blob Storage.

### 2. Data Engineering and Feature Engineering

The platform processes historical financial data and generates technical indicators used by the forecasting models.

Key features include:

- Open, High, Low, Close, and Volume (OHLCV).
- Daily stock returns.
- Lagged returns.
- Simple Moving Average (SMA).
- Exponential Moving Average (EMA).
- Relative Strength Index (RSI).
- Moving Average Convergence Divergence (MACD).
- Historical volatility.
- Price momentum.
- Trading volume changes.
- Price ratios.

### 3. Machine Learning Forecasting

MarketPulse implements a hybrid forecasting approach using:

#### Long Short-Term Memory (LSTM)

LSTM is used to learn temporal relationships and sequential patterns in historical stock market data.

The model uses a 60-trading-day lookback window to estimate the next trading session's return.

#### XGBoost

XGBoost uses engineered financial features to capture nonlinear relationships between technical indicators and stock price movements.

#### Ensemble Forecasting

The final prediction combines the outputs of both models using equal weights.

Final Prediction:

    Predicted Close = (0.5 × LSTM Prediction)
                    + (0.5 × XGBoost Prediction)

The platform stores forecast results and evaluates them when the corresponding actual market prices become available.

### 4. Interactive Web Dashboard

The MarketPulse frontend provides:

- Latest available stock price.
- Predicted next trading session closing price.
- Expected percentage return.
- Latest trading volume.
- Five-minute, hourly, and daily price charts.
- Market open, high, low, and close statistics.
- Model performance indicators.
- Data freshness indicators.
- Automatic dashboard refresh every 60 seconds.
- Manual data refresh functionality.
- API availability monitoring.
- Responsive desktop and mobile layouts.

### 5. Business Intelligence

Microsoft Power BI provides additional financial analytics and model evaluation visualizations.

The dashboard includes:

- Historical stock price trends.
- Hourly market performance.
- Predicted versus actual stock prices.
- Mean Absolute Error (MAE).
- Mean Absolute Percentage Error (MAPE).
- Directional accuracy.
- Forecast evaluation history.
- Configured scheduled dataset refresh.

### 6. Cloud Deployment and Security

- Microsoft Azure App Service.
- Azure Blob Storage.
- Azure Container Registry.
- Docker containerization.
- System-assigned managed identity.
- Role-Based Access Control (RBAC).
- Container-level read-only permissions for the production API.
- GitHub Actions authentication through OpenID Connect (OIDC).
- HTTPS-enabled production application.
- Storage connection string removed from production application settings.

---

## System Architecture

```mermaid
flowchart TD

    A[Yahoo Finance Market Data]

    B[GitHub Actions Five-Minute Pipeline]
    C[GitHub Actions Hourly Pipeline]

    D[Data Cleaning and Validation]
    E[Feature Engineering]

    F[LSTM Model]
    G[XGBoost Model]

    H[Ensemble Forecasting]
    I[Prediction Evaluation]

    J[(Azure Blob Storage)]

    K[FastAPI Backend]
    L[Docker Container]
    M[Azure App Service]

    N[Interactive Web Dashboard]
    O[Power BI Dashboard]

    A --> B
    A --> C

    B --> D
    D --> J

    C --> E
    E --> F
    E --> G

    F --> H
    G --> H

    H --> I
    C --> J
    H --> J
    I --> J

    J --> K
    K --> L
    L --> M

    M --> N
    J --> O
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | XGBoost, Scikit-learn |
| Deep Learning | TensorFlow, Keras, LSTM |
| Financial Data | Yahoo Finance, yfinance |
| Market Calendar | pandas-market-calendars |
| Backend Development | FastAPI, Uvicorn |
| Frontend Development | HTML, CSS, JavaScript |
| Data Visualization | Chart.js, Microsoft Power BI |
| Cloud Platform | Microsoft Azure |
| Cloud Storage | Azure Blob Storage |
| Container Registry | Azure Container Registry |
| Application Hosting | Azure App Service |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Cloud Authentication | Managed Identity, OIDC, RBAC |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## Repository Structure

The following structure highlights the primary components of the project.

```text
MarketPulse/
│
├── .github/
│   └── workflows/
│       ├── data-pipeline.yml
│       └── intraday-pipeline.yml
│
├── artifacts/
│   ├── tuned_lstm_model.keras
│   ├── xgboost_model.json
│   ├── lstm_feature_scaler.joblib
│   ├── lstm_target_scaler.joblib
│   └── lstm_metadata.json
│
├── data/
│
├── src/
│   └── marketpulse/
│       │
│       ├── api/
│       │   └── main.py
│       │
│       ├── frontend/
│       │   ├── index.html
│       │   ├── style.css
│       │   └── script.js
│       │
│       ├── ingestion/
│       │   ├── fetch_5min_data.py
│       │   ├── fetch_hourly_data.py
│       │   └── update_data.py
│       │
│       ├── pipeline/
│       │   ├── run_pipeline.py
│       │   └── run_intraday_pipeline.py
│       │
│       └── storage/
│           └── azure_blob.py
│
├── tests/
├── Dockerfile
├── requirements-api.txt
├── requirements-intraday.txt
├── .dockerignore
├── .gitignore
└── README.md
```

Raw market datasets and sensitive configuration files are excluded from version control.

---

## Data Storage

MarketPulse uses Azure Blob Storage as its persistent cloud data layer.

The primary datasets include:

| Dataset | Description |
|---|---|
| MSFT_stock_data.csv | Historical daily stock market data |
| MSFT_hourly_data.csv | Hourly stock market observations |
| MSFT_5min_data.csv | Five-minute stock market observations |
| prediction_history.csv | Stored machine learning forecasts |
| prediction_daily_metrics.csv | Daily forecast evaluation results |

The production API retrieves these datasets directly from Azure Blob Storage using managed identity authentication.

---

## Automated Data Pipeline

MarketPulse implements two independent automated data pipelines.

### Five-Minute Market Data Pipeline

The intraday pipeline is configured to run at five-minute intervals during a weekday scheduling window.

Its responsibilities include:

1. Verify the current trading session.
2. Download the existing intraday dataset.
3. Retrieve recent stock market observations.
4. Validate and normalize incoming records.
5. Exclude incomplete five-minute observations.
6. Remove duplicate records.
7. Maintain a rolling 30-day intraday dataset.
8. Upload the updated dataset to Azure Blob Storage.

### Hourly Data and Forecasting Pipeline

The main pipeline is configured to run hourly on weekdays.

Its responsibilities include:

1. Download existing datasets from Azure Blob Storage.
2. Update daily and hourly market data.
3. Validate completed trading sessions.
4. Generate a new forecast when an eligible trading session is completed.
5. Prevent duplicate daily forecasts.
6. Evaluate previous forecasts against actual market prices.
7. Calculate model performance metrics.
8. Synchronize updated datasets with Azure Blob Storage.

Forecast generation is based on completed trading sessions rather than every five-minute market observation.

---

## Data Refresh Frequency

| Component | Configured Frequency |
|---|---|
| Five-minute market ingestion | Every 5 minutes within the configured scheduling window |
| Main data pipeline | Hourly on weekdays |
| Daily stock forecasting | Once per eligible completed trading session |
| Forecast evaluation | During main pipeline execution |
| Web dashboard | Every 60 seconds |
| Power BI | Hourly during the configured weekday refresh window |
| Manual dashboard refresh | On demand |

GitHub Actions scheduling and external market data availability may introduce delays. Therefore, MarketPulse is described as a near-real-time platform rather than a guaranteed real-time trading system.

The manual dashboard refresh retrieves the latest stored data; it does not directly trigger market data ingestion.

---

## REST API Endpoints

The backend is developed using FastAPI and provides the following endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Interactive MarketPulse dashboard |
| GET | /health | Application health status |
| GET | /predict | Latest stored stock forecast in production |
| GET | /metrics | Forecast evaluation metrics |
| GET | /market/latest | Latest market observation |
| GET | /market/history | Historical market observations |
| GET | /docs | Interactive Swagger documentation |
| GET | /redoc | ReDoc API documentation |

### Supported Market Intervals

- `5m` — Five-minute observations.
- `1h` — Hourly observations.
- `1d` — Daily observations.

### Example API Requests

Retrieve the application health status:

```bash
curl https://marketpulse-api.azurewebsites.net/health
```

Retrieve the latest five-minute stock observation:

```bash
curl "https://marketpulse-api.azurewebsites.net/market/latest?interval=5m"
```

Retrieve the latest 100 hourly observations:

```bash
curl "https://marketpulse-api.azurewebsites.net/market/history?interval=1h&limit=100"
```

Retrieve the latest stock forecast:

```bash
curl https://marketpulse-api.azurewebsites.net/predict
```

Retrieve model evaluation metrics:

```bash
curl https://marketpulse-api.azurewebsites.net/metrics
```

### Example Prediction Response

The following response was recorded on December 7, 2026.

```json
{
  "ticker": "MSFT",
  "latest_available_date": "2026-12-07",
  "actual_latest_close": 458.57,
  "predicted_next_day_return_pct": 0.4094,
  "predicted_next_day_close": 460.45,
  "lookback_days": 60,
  "model": "Tuned LSTM + XGBoost Ensemble",
  "forecast_source": "stored",
  "data_source": "azure"
}
```

The example represents a historical forecast response, not a current stock price or investment recommendation.

---

## Model Evaluation

MarketPulse evaluates forecasting performance using the following metrics.

### Mean Absolute Error (MAE)

Measures the average absolute difference between predicted and actual stock prices.

### Mean Absolute Percentage Error (MAPE)

Measures the average prediction error relative to the actual stock price, expressed as a percentage.

### Root Mean Squared Error (RMSE)

Measures prediction error while assigning greater importance to larger errors. RMSE is used during historical model evaluation.

### Directional Accuracy

Measures how frequently the model correctly predicts whether the stock price will increase or decrease.

### Preliminary Production Results

The following results were recorded on December 7, 2026.

| Evaluation Metric | Observed Result |
|---|---:|
| Mean Absolute Error | $2.12 |
| Mean Absolute Percentage Error | 0.4605% |
| Directional Accuracy | 100.00% |
| Total Daily Forecasts | 3 |
| Evaluated Forecasts | 2 |
| Pending Forecasts | 1 |

These results represent an initial production evaluation with a limited number of observations.

A larger evaluation period is required before drawing conclusions about the reliability or generalization performance of the forecasting model.

The ensemble has not yet demonstrated consistent superiority over the historical baseline models.

---

## Local Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Conda or Python virtual environment
- Docker (optional)
- Azure CLI (for cloud-connected development)
- Appropriate Azure Storage permissions

### Step 1: Clone the Repository

```bash
git clone https://github.com/BeriHimanshu/MarketPulse.git
cd MarketPulse
```

### Step 2: Create a Python Environment

```bash
conda create -n marketpulse python=3.11 -y
conda activate marketpulse
```

Alternatively, create a standard Python virtual environment:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements-api.txt
```

For intraday pipeline development:

```bash
pip install -r requirements-intraday.txt
```

### Step 4: Configure the Application

MarketPulse supports both local and Azure-based data sources.

#### Local Data Configuration

Place the required market datasets in the `data/` directory and ensure that the trained model artifacts are available in `artifacts/`.

```bash
export PYTHONPATH=src
export MARKETPULSE_DATA_SOURCE=local
```

The raw datasets are not included in the repository and must be prepared or obtained separately.

#### Azure Data Configuration

Authenticate using Azure CLI:

```bash
az login
```

Configure the storage environment:

```bash
export PYTHONPATH=src
export MARKETPULSE_DATA_SOURCE=azure
export AZURE_STORAGE_AUTH_MODE=azure_cli
export AZURE_STORAGE_ACCOUNT_URL=https://YOUR_STORAGE_ACCOUNT.blob.core.windows.net
export AZURE_STORAGE_CONTAINER=marketpulse-data
```

Replace `YOUR_STORAGE_ACCOUNT` with the appropriate Azure Storage account name.

The authenticated Azure user must have the required Storage Blob Data Reader permissions.

### Step 5: Start the FastAPI Application

```bash
python -m uvicorn marketpulse.api.main:app \
  --host 127.0.0.1 \
  --port 8000
```

Open the application:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Running with Docker

MarketPulse is containerized to provide a consistent application runtime.

### Build the Docker Image

```bash
docker build -t marketpulse-api .
```

### Run with Local Datasets

```bash
docker run --rm \
  --name marketpulse-container \
  -p 8000:8000 \
  -e MARKETPULSE_DATA_SOURCE=local \
  -v "$(pwd)/data:/app/data" \
  marketpulse-api
```

The local data directory must contain the required datasets.

Open:

```text
http://localhost:8000
```

For production deployment, the Docker container is hosted on Azure App Service and configured to authenticate with Azure Blob Storage through its system-assigned managed identity.

---

## Continuous Integration and Deployment

GitHub Actions automates the application testing and deployment process.

```mermaid
flowchart LR

    A[Developer Code Changes]
    B[GitHub Main Branch]
    C[Automated Regression Tests]
    D[Docker Image Build]
    E[Azure Container Registry]
    F[Azure App Service]
    G[Production Verification]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

The CI/CD workflow includes:

1. Repository checkout.
2. Python environment configuration.
3. Dependency installation.
4. Automated API regression testing.
5. Azure authentication through OIDC.
6. Docker image creation.
7. Container image upload to Azure Container Registry.
8. Azure App Service deployment.
9. Production API verification.

The scheduled data pipelines operate independently of the application deployment workflow.

---

## Security Implementation

MarketPulse follows a least-privilege approach to cloud resource access.

### Production Application

- System-assigned managed identity enabled.
- Storage Blob Data Reader role assigned at the data container level.
- No storage connection string required by the production application.
- HTTPS-enabled application access.

### GitHub Actions

- OpenID Connect authentication with Microsoft Azure.
- No long-lived Azure client secret required for workflow authentication.
- Role-based access to deployment and storage resources.
- Separate permissions for application reads and pipeline writes.

### Repository Security

- Sensitive credentials excluded from version control.
- Environment-based configuration.
- Raw datasets excluded from Git tracking.
- Approved dataset filename validation.

The production dashboard and its read-only API endpoints are intentionally publicly accessible for demonstration purposes.

---

## Testing and Validation

MarketPulse has undergone automated regression testing and manual production validation.

### Automated Testing

Run the test suite using:

```bash
PYTHONPATH=src python -m pytest -v
```

Pytest must be installed in the active development environment.

Latest recorded automated regression test results:

| Result | Count |
|---|---:|
| Passed | 27 |
| Failed | 0 |

### Production Frontend Testing

| Test Case | Result |
|---|---|
| Dashboard availability | Passed |
| API status indicator | Passed |
| Latest stock price | Passed |
| Predicted closing price | Passed |
| Predicted percentage return | Passed |
| Five-minute chart | Passed |
| Hourly chart | Passed |
| Daily chart | Passed |
| Manual refresh | Passed |
| Model performance metrics | Passed |
| Power BI dashboard link | Passed |
| API documentation link | Passed |

### Cloud Security Testing

- Managed identity authentication verified.
- Production health endpoint verified.
- Azure market data retrieval verified.
- Stored forecast retrieval verified.
- Model evaluation metrics retrieval verified.
- Production data access verified after removing the storage connection string.

### Remaining Operational Validation

- Reliable automatic five-minute ingestion during trading sessions.
- Power BI scheduled refresh execution.
- Long-term application availability and forecasting performance.

---

## Current Project Status

| Component | Status |
|---|---|
| Market data ingestion | Implemented |
| Data preprocessing | Implemented |
| Feature engineering | Implemented |
| LSTM forecasting | Implemented |
| XGBoost forecasting | Implemented |
| Ensemble forecasting | Implemented |
| Forecast evaluation | Implemented |
| FastAPI backend | Deployed |
| Interactive frontend | Deployed and tested |
| Azure Blob Storage | Operational |
| Docker containerization | Completed |
| GitHub Actions CI/CD | Verified |
| Hourly automated pipeline | Scheduled runs observed |
| Five-minute data pipeline | Manual execution verified |
| Automatic five-minute scheduling | Pending operational verification |
| Power BI dashboard | Implemented |
| Power BI scheduled refresh | Configured; verification pending |
| Managed identity authentication | Verified |

---

## Project Limitations

- The current implementation supports Microsoft Corporation (MSFT) stock only.
- Market data availability depends on an external data provider.
- Scheduled workflows may experience execution delays.
- The platform does not provide guaranteed real-time exchange data.
- Financial market volatility can reduce forecasting accuracy.
- Preliminary production evaluation results are based on a small number of forecasts.
- The ensemble has not yet demonstrated consistent improvement over baseline forecasting models.
- Automated model retraining is not currently implemented.
- The platform does not execute financial trades.

---

## Future Enhancements

- Extend forecasting support to multiple stock tickers.
- Implement automated model retraining.
- Introduce additional forecasting models.
- Optimize ensemble model weights.
- Expand historical backtesting and walk-forward validation.
- Integrate financial news and sentiment analysis.
- Introduce model drift monitoring.
- Implement automated alerts for market data and pipeline failures.
- Improve market-session-aware data freshness indicators.
- Explore more reliable cloud-native scheduling mechanisms.
- Add application monitoring and performance optimization.

---

## Learning Outcomes

The development of MarketPulse provided practical experience in:

- Financial time-series analysis.
- Machine learning and deep learning.
- Financial feature engineering.
- Automated data engineering pipelines.
- REST API development.
- Cloud architecture and deployment.
- Docker containerization.
- Continuous integration and continuous deployment.
- Cloud identity and access management.
- Business intelligence and data visualization.
- End-to-end machine learning application development.

---

## Author

**Himanshu Himanshu**

Master of Science in Data Science

New Jersey Institute of Technology (NJIT)

Graduate Capstone Project

GitHub: [BeriHimanshu](https://github.com/BeriHimanshu)

---

## Acknowledgments

This project was developed as part of the graduate capstone experience at the New Jersey Institute of Technology.

Special acknowledgment to the faculty and academic resources that supported the development of this project.

The project also utilizes open-source technologies and financial data resources, including Python, TensorFlow, XGBoost, FastAPI, Yahoo Finance, Microsoft Azure, and GitHub Actions.

---

## Disclaimer

MarketPulse is developed for academic, educational, and research purposes.

The forecasts and financial analytics presented by the platform are generated using historical market data and machine learning models. They should not be interpreted as financial advice or guarantees of future stock market performance.

Market data may be delayed, incomplete, or subject to external provider limitations.

Users should independently verify financial information before making any investment decisions.

---

**MarketPulse — Connecting Data Engineering, Machine Learning, Cloud Computing, and Financial Analytics.**