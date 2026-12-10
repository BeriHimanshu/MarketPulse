# MarketPulse — Near-Real-Time Stock Forecasting & Analytics Platform

## Project Overview

MarketPulse is a cloud-based financial analytics and machine learning platform developed to automate stock market data collection, financial feature engineering, next-session stock price forecasting, and performance evaluation.

The platform integrates data engineering, machine learning, cloud computing, REST API development, and business intelligence into a unified application.

The current implementation focuses on Microsoft Corporation (MSFT).

## Project Links

- Live Application: https://marketpulse-api.azurewebsites.net/
- API Documentation: https://marketpulse-api.azurewebsites.net/docs
- GitHub Repository: https://github.com/BeriHimanshu/MarketPulse
- API Health: https://marketpulse-api.azurewebsites.net/health
- Latest Forecast: https://marketpulse-api.azurewebsites.net/predict
- Evaluation Metrics: https://marketpulse-api.azurewebsites.net/metrics

---

## Project Objectives

- Automate financial market data ingestion.
- Process five-minute, hourly, and daily stock observations.
- Generate technical indicators and financial features.
- Implement LSTM and XGBoost forecasting models.
- Combine model predictions through ensemble forecasting.
- Automate daily forecast generation and evaluation.
- Deploy a publicly accessible cloud-based application.
- Integrate interactive financial dashboards.
- Implement secure cloud authentication.
- Automate application testing and deployment.

---

## Key Features

- Automated five-minute market data ingestion.
- Automated hourly market data ingestion.
- Market-calendar-aware scheduling.
- Completed candle validation.
- Duplicate observation prevention.
- Conditional Azure Blob Storage updates.
- Financial feature engineering using 19 features.
- LSTM forecasting using 60 trading sessions.
- XGBoost regression forecasting.
- Equal-weight ensemble forecasting.
- Automated daily forecast publication.
- Historical forecast evaluation.
- Interactive web dashboard.
- Power BI analytics dashboard.
- REST API endpoints.
- Docker containerization.
- GitHub Actions CI/CD.
- Azure managed identity authentication.

---

## System Architecture

```mermaid
flowchart TD
    A[Yahoo Finance] --> B[Azure Functions: Intraday Ingestion]
    B --> C[Validation and Deduplication]
    C --> D[(Azure Blob Storage)]

    E[Azure Functions: Daily Timer] --> F[GitHub Actions Daily Pipeline]
    A --> F

    F --> G[Daily Data and Feature Engineering]
    G --> H[LSTM Model]
    G --> I[XGBoost Model]

    H --> J[Equal-Weight Return Ensemble]
    I --> J

    J --> K[Forecast Generation and Evaluation]
    K --> D

    D --> L[FastAPI Backend]
    L --> M[Interactive Web Dashboard]
    D --> N[Power BI Dashboard]

    O[GitHub Actions CI/CD] --> P[Azure Container Registry]
    P --> Q[Azure App Service]
    Q --> L
```

MarketPulse separates financial data ingestion, forecasting, storage, application serving, and deployment responsibilities.

Azure Functions manages scheduled ingestion, while GitHub Actions executes the daily forecasting workflow and application CI/CD.

Azure Blob Storage provides a shared data layer for the forecasting pipeline, REST API, and business intelligence dashboards.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Financial Data | Yahoo Finance, yfinance |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | XGBoost, Scikit-learn |
| Backend | FastAPI |
| Application Server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Data Visualization | Chart.js |
| Business Intelligence | Microsoft Power BI |
| Cloud Platform | Microsoft Azure |
| Cloud Storage | Azure Blob Storage |
| Scheduled Automation | Azure Functions |
| Application Hosting | Azure App Service |
| Container Registry | Azure Container Registry |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Testing | Pytest |
| Authentication | Managed Identity, OIDC |
| Market Calendar | pandas-market-calendars |

---

## Architectural Decisions and Trade-offs

| Decision | Justification | Trade-off |
|---|---|---|
| Azure Functions | Market-aware scheduled ingestion | Requires cloud monitoring |
| Azure Blob Storage | Simple and economical CSV storage | Limited transactional and querying capabilities |
| FastAPI | Lightweight REST API development | Requires application hosting |
| Docker | Consistent deployment environment | Container startup overhead |
| LSTM | Captures temporal relationships | Higher computational complexity |
| XGBoost | Captures nonlinear feature relationships | Does not directly process sequences |
| Equal-weight ensemble | Simple and interpretable model combination | Weights are not independently optimized |
| Managed Identity | Reduces credential exposure | Requires Azure role configuration |
| GitHub Actions | Automated testing and deployment | Workflow execution delays are possible |

The architecture is a modular cloud application rather than a fully distributed microservices platform.

---

## Financial Data Ingestion

MarketPulse retrieves historical and intraday financial market data using Yahoo Finance through the yfinance Python library.

The supported financial observations include:

- Open price.
- High price.
- Low price.
- Closing price.
- Trading volume.
- Observation timestamp.
- Stock ticker.

### Supported Data Intervals

| Interval | Purpose |
|---|---|
| Five-minute | Near-real-time market monitoring |
| Hourly | Intraday trend analysis |
| Daily | Historical analysis and next-session forecasting |

MarketPulse does not provide guaranteed exchange-level real-time market data.

---

## Automated Data Pipeline

### Five-Minute Ingestion

An Azure Function executes every five minutes and checks whether the current time falls within an eligible NASDAQ trading window.

The ingestion process:

1. Checks the market trading calendar.
2. Retrieves recent five-minute observations.
3. Reads the existing cloud dataset.
4. Normalizes timestamps to UTC.
5. Validates numeric observations.
6. Excludes incomplete candles.
7. Removes duplicate records.
8. Applies a rolling 30-day retention period.
9. Conditionally uploads the updated dataset.

### Hourly Ingestion

A separate Azure Function checks every 15 minutes for completed hourly observations.

The pipeline accounts for market opening and closing times, including shortened final trading-session candles.

Only completed hourly observations are retained.

### Daily Forecasting Automation

A third Azure Function checks every 15 minutes for an eligible daily forecasting window.

The configured forecasting window begins 45 minutes after the scheduled market close and ends four hours after the close.

The daily automation:

1. Identifies the completed trading session.
2. Checks whether a forecast already exists.
3. Checks for active forecasting workflows.
4. Applies dispatch retry limits.
5. Dispatches the GitHub Actions daily workflow.
6. Updates completed daily market data.
7. Generates financial features.
8. Produces the next-session forecast.
9. Evaluates previously published forecasts.
10. Uploads updated daily datasets to Azure Blob Storage.

Successful daily workflow execution and forecast publication were verified on December 8, 2026.

Direct Azure Function dispatch-log confirmation for that execution remains pending.

### Concurrency and Duplicate Prevention

MarketPulse uses ticker and timestamp combinations to identify duplicate intraday observations.

Azure Blob Storage ETags are used for conditional intraday updates. If another process modifies a blob after it has been read, the conditional write can reject the stale update.

The daily pipeline checks whether a forecast already exists for the relevant baseline trading date.

These mechanisms reduce duplicate publication and lost updates but do not provide cross-file transactional guarantees.

The original GitHub Actions intraday workflow is retained for manual recovery. It should not be executed concurrently with the Azure ingestion functions.

---

## Data Refresh Frequency

| Component | Frequency |
|---|---|
| Five-minute ingestion | Every 5 minutes |
| Hourly ingestion | Checks every 15 minutes |
| Daily forecasting | Once per eligible completed trading session |
| Forecast evaluation | During daily pipeline execution |
| Web dashboard | Every 60 seconds |
| Power BI | Configured hourly weekday refresh |
| Manual dashboard refresh | On demand |

Ingestion is subject to market-calendar checks, external data availability, and cloud execution conditions.

Manual dashboard refresh retrieves stored data rather than initiating a new ingestion process.

---

## Financial Feature Engineering

MarketPulse generates 19 financial features from historical stock market observations.

| Feature | Description |
|---|---|
| Daily_Return | Daily percentage price movement |
| Return_Lag_1 | Previous session return |
| Return_Lag_5 | Lagged return |
| Return_Lag_10 | Lagged return |
| SMA_20_Ratio | Relative 20-session moving average |
| SMA_50_Ratio | Relative 50-session moving average |
| EMA_20_Ratio | Relative exponential moving average |
| RSI | Relative Strength Index |
| MACD_Ratio | Relative MACD indicator |
| Volatility_5 | Short-term volatility |
| Volatility_10 | Intermediate volatility |
| Volatility_20 | Longer-window volatility |
| Momentum_5 | Five-session momentum |
| Momentum_10 | Ten-session momentum |
| Volume_Change | Trading volume change |
| Volume_Log | Log-transformed trading volume |
| Open_Close_Ratio | Opening-to-closing price relationship |
| High_Close_Ratio | High-to-closing price relationship |
| Low_Close_Ratio | Low-to-closing price relationship |

The forecasting target is the next trading session's return.

```text
Next-Session Return = (Next Close / Current Close) - 1
```

Historical training and testing use chronological data separation rather than random shuffling.

---

## Machine Learning Models

### Long Short-Term Memory

The LSTM model processes sequences of historical financial features to capture temporal relationships in stock market observations.

| Parameter | Configuration |
|---|---|
| Model Type | LSTM |
| Input Features | 19 |
| Lookback Window | 60 trading sessions |
| Prediction Target | Next-session return |
| Framework | TensorFlow / Keras |

### XGBoost

XGBoost uses the latest available engineered feature row to estimate the next-session return.

The model captures nonlinear relationships between financial indicators, historical returns, volatility, momentum, and trading volume.

### Ensemble Forecasting

MarketPulse combines the LSTM and XGBoost predictions using equal weights.

```text
Ensemble Return =
    (0.5 × LSTM Return) + (0.5 × XGBoost Return)
```

The predicted closing price is calculated as:

```text
Predicted Close = Current Close × (1 + Ensemble Return)
```

Returns used in these calculations are expressed as decimals.

The ensemble was designed to combine temporal learning and nonlinear feature-based prediction.

Historical experiments did not establish consistent superiority over the individual LSTM model or naive forecasting baseline.

---

## Cloud Storage

MarketPulse uses Azure Blob Storage to maintain financial datasets and forecasting results.

| Dataset | Purpose |
|---|---|
| MSFT_stock_data.csv | Historical daily market data |
| MSFT_hourly_data.csv | Hourly market observations |
| MSFT_5min_data.csv | Five-minute market observations |
| prediction_history.csv | Published forecast history |
| prediction_daily_metrics.csv | Consolidated forecast evaluation |

Raw financial datasets are excluded from Git tracking.

Cloud-connected development requires appropriate Azure Storage permissions.

---

## REST API

MarketPulse provides REST API endpoints through FastAPI.

| Endpoint | Method | Description |
|---|---|---|
| / | GET | Interactive web application |
| /health | GET | Application health status |
| /predict | GET | Latest available forecast |
| /metrics | GET | Forecast evaluation metrics |
| /market/latest | GET | Latest market observation |
| /market/history | GET | Historical market observations |
| /docs | GET | Interactive API documentation |

### Example API Requests

```bash
curl https://marketpulse-api.azurewebsites.net/health
```

```bash
curl "https://marketpulse-api.azurewebsites.net/market/latest?interval=5m"
```

```bash
curl "https://marketpulse-api.azurewebsites.net/market/history?interval=1h&limit=100"
```

```bash
curl https://marketpulse-api.azurewebsites.net/predict
```

```bash
curl https://marketpulse-api.azurewebsites.net/metrics
```

### Example Forecast Response

The following production forecast was recorded on December 8, 2026.

```json
{
  "ticker": "MSFT",
  "latest_available_date": "2026-12-08",
  "actual_latest_close": 476.88,
  "predicted_next_day_return_pct": -0.0115,
  "predicted_next_day_close": 476.83,
  "lookback_days": 60,
  "model": "Tuned LSTM + XGBoost Ensemble",
  "forecast_source": "stored",
  "data_source": "azure"
}
```

This response represents a historical forecast snapshot rather than a current market price.

---

## Interactive Web Application

The MarketPulse web application provides:

- Latest stock price.
- Predicted next-session closing price.
- Predicted percentage return.
- Five-minute price charts.
- Hourly price charts.
- Daily historical charts.
- Trading volume information.
- Market data timestamps.
- Forecast evaluation metrics.
- API health indicators.
- Automatic dashboard refresh.
- Manual refresh controls.
- Power BI dashboard navigation.

The application is publicly accessible through Azure App Service.

---

## Power BI Dashboard

MarketPulse integrates Microsoft Power BI with Azure Blob Storage for financial analytics and forecasting performance visualization.

### Market Overview

- Historical stock price trends.
- Hourly market observations.
- Latest available hourly price.
- Trading volume.
- Market data timestamps.

### Forecasting Performance

- Predicted versus actual closing prices.
- Mean Absolute Error.
- Mean Absolute Percentage Error.
- Directional accuracy.
- Evaluated forecast count.

Scheduled Power BI refresh execution and updated cloud data were observed during production validation.

Access to the Power BI report may require organizational authentication and appropriate sharing permissions.

---

## Historical Model Evaluation

The following results were obtained during historical model comparison.

| Model | RMSE | MAE | Directional Accuracy |
|---|---:|---:|---:|
| Naive Baseline | 7.1327 | 4.8736 | — |
| Original LSTM | 7.1429 | 4.8741 | 52.62% |
| XGBoost | 7.3652 | 5.0328 | 51.14% |
| Original Ensemble | 7.1876 | 4.8923 | 52.08% |
| Tuned LSTM | 7.1336 | 4.8734 | 51.68% |

The tuned LSTM reduced RMSE by approximately 0.13% compared with the original LSTM.

The naive baseline achieved the lowest historical RMSE among these recorded results.

The tuned ensemble requires additional independent historical evaluation before claims of improved forecasting performance can be established.

---

## Production Forecast Evaluation

The following production metrics were recorded on December 8, 2026.

| Evaluation Metric | Observed Result |
|---|---:|
| Mean Absolute Error | $6.89 |
| Mean Absolute Percentage Error | 1.4554% |
| Directional Accuracy | 100.00% |
| Total Daily Forecasts | 4 |
| Evaluated Forecasts | 3 |
| Pending Forecasts | 1 |

These results represent a preliminary production evaluation.

The evaluated sample is small and includes forecasts generated using different model configurations.

The observed directional accuracy should not be interpreted as evidence of long-term predictive reliability.

---

## Testing and Validation

### Automated Testing

Run the complete local test suite using:

```bash
pip install pytest httpx
PYTHONPATH=src python -m pytest tests/ -v
```

### Recorded Validation Results

| Validation Category | Result |
|---|---:|
| Automated regression tests | 27/27 passed |
| Manual frontend checks | 12/12 passed |
| Consolidated functional checks | 20/21 verified |

These categories may overlap and should not be added together as independent test counts.

Test pass rate does not represent code coverage.

### Manual Frontend Testing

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
| Forecast evaluation metrics | Passed |
| Power BI dashboard link | Passed |
| API documentation link | Passed |

### Operational Validation

- Automatic five-minute ingestion observed.
- Automatic hourly ingestion observed.
- Daily forecasting workflow execution verified.
- Daily forecast publication verified.
- Power BI scheduled refresh observed.
- Production API functionality verified.
- Managed identity authentication verified.
- GitHub Actions CI/CD execution verified.

### Remaining Validation

- Direct Azure Function daily dispatch-log confirmation.
- Long-term forecasting performance.
- Independent reproducibility of local setup.
- Zero-downtime application deployment.
- Extended load and scalability testing.

---

## Repository Structure

The following is a simplified overview of the project repository.

```text
MarketPulse/
├── .github/
│   └── workflows/
│       ├── ci-cd.yml
│       ├── data-pipeline.yml
│       └── intraday-pipeline.yml
├── azure_functions/
│   └── intraday/
│       ├── function_app.py
│       ├── host.json
│       └── requirements.txt
├── src/
│   └── marketpulse/
│       ├── api/
│       ├── frontend/
│       ├── features/
│       ├── ingestion/
│       ├── models/
│       ├── pipeline/
│       └── storage/
├── artifacts/
├── data/
├── tests/
├── Dockerfile
├── requirements-api.txt
├── requirements-intraday.txt
├── .gitignore
└── Readme.md
```

---

## Local Installation and Setup

### Prerequisites

- Python 3.11.
- Git.
- Conda or Python virtual environment.
- Docker (optional).
- Azure CLI for cloud-connected development.
- Appropriate Azure Storage permissions.

### Step 1: Clone the Repository

```bash
git clone https://github.com/BeriHimanshu/MarketPulse.git
cd MarketPulse
```

### Step 2: Create the Python Environment

```bash
conda create -n marketpulse python=3.11 -y
conda activate marketpulse
```

Alternatively:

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

For automated testing:

```bash
pip install pytest httpx
```

### Step 4: Configure Local Data

```bash
export PYTHONPATH=src
export MARKETPULSE_DATA_SOURCE=local
```

Place the required financial datasets in the data directory and ensure that the trained model artifacts are available.

Raw datasets are not distributed through the repository and must be obtained or prepared separately.

### Step 5: Start the Application

```bash
python -m uvicorn marketpulse.api.main:app \
  --host 127.0.0.1 \
  --port 8000
```

Application:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### Azure-Connected Development

Authenticate with Azure:

```bash
az login
```

Configure the environment:

```bash
export PYTHONPATH=src
export MARKETPULSE_DATA_SOURCE=azure
export AZURE_STORAGE_AUTH_MODE=azure_cli
export AZURE_STORAGE_ACCOUNT_URL=https://YOUR_STORAGE_ACCOUNT.blob.core.windows.net
export AZURE_STORAGE_CONTAINER=marketpulse-data
```

Replace YOUR_STORAGE_ACCOUNT with the appropriate storage account name.

The authenticated user must have the necessary Azure Storage permissions.

---

## Docker Containerization

### Build the Docker Image

```bash
docker build -t marketpulse-api .
```

### Run the Container

```bash
docker run --rm \
  --name marketpulse-container \
  -p 8000:8000 \
  -e MARKETPULSE_DATA_SOURCE=local \
  -v "$(pwd)/data:/app/data" \
  marketpulse-api
```

The required local datasets must be available in the mounted data directory.

Open:

http://localhost:8000

The production Docker container is hosted on Azure App Service.

---

## Continuous Integration and Deployment

```mermaid
flowchart LR
    A[Code Changes] --> B[GitHub]
    B --> C[Regression Tests]
    C --> D[Docker Build]
    D --> E[Azure Container Registry]
    E --> F[Azure App Service]
    F --> G[Production Verification]
```

GitHub Actions automates:

1. Repository checkout.
2. Python environment configuration.
3. Dependency installation.
4. Selected API regression tests.
5. Azure authentication using OIDC.
6. Docker image creation.
7. Container image publication.
8. Azure App Service deployment.
9. Production API verification.

Application deployment is separated from financial data processing.

Documentation-only changes are excluded by the configured CI/CD push path filters.

Zero-downtime deployment has not been independently demonstrated.

---

## Security Implementation

### Production Application

- System-assigned managed identity.
- Container-scoped Storage Blob Data Reader permissions.
- HTTPS application access.
- Environment-based configuration.
- No storage connection string required for production dataset access.

### Azure Functions

- Managed identity for financial dataset access.
- Container-scoped storage write permissions.
- GitHub workflow dispatch credentials stored in Function App settings.
- Conditional Blob Storage updates.

### GitHub Actions

- OpenID Connect authentication with Microsoft Azure.
- No long-lived Azure client secret required for OIDC authentication.
- Role-based cloud resource access.
- Separate application and pipeline responsibilities.

### Repository Security

- Sensitive credentials excluded from version control.
- Raw datasets excluded from Git tracking.
- Approved dataset filename validation.
- Environment-based configuration.

The public application and read-only API endpoints are intentionally accessible for academic demonstration.

---

## Current Project Status

| Component | Status |
|---|---|
| Financial data ingestion | Implemented |
| Financial feature engineering | Implemented |
| LSTM forecasting | Implemented |
| XGBoost forecasting | Implemented |
| Ensemble forecasting | Implemented |
| Forecast evaluation | Implemented |
| FastAPI backend | Deployed |
| Interactive frontend | Deployed and tested |
| Azure Blob Storage | Operational |
| Docker containerization | Completed |
| GitHub Actions CI/CD | Verified |
| Automatic five-minute ingestion | Verified |
| Automatic hourly ingestion | Verified |
| Daily forecasting workflow | Execution and publication verified |
| Daily Azure Function dispatch | Implemented; direct log verification pending |
| Power BI dashboard | Implemented |
| Power BI scheduled refresh | Verified |
| Managed identity authentication | Verified |
| Automated model retraining | Future enhancement |

---

## Engineering Challenges and Lessons Learned

### Unreliable Scheduled Workflows

The original implementation relied on GitHub Actions scheduling for intraday ingestion.

Scheduled execution was not sufficiently reliable for the intended near-real-time update frequency.

The ingestion architecture was migrated to Azure Functions, separating market data collection from application deployment.

### Concurrent Dataset Updates

Multiple data processing operations introduced the risk of stale updates and duplicate records.

MarketPulse uses timestamp-based deduplication and conditional Blob Storage writes to reduce these risks.

### Forecasting Performance

The ensemble did not consistently outperform simpler historical forecasting baselines.

This demonstrated the importance of empirical benchmarking rather than assuming that increased model complexity guarantees better performance.

### Cloud Deployment

Container initialization and application deployment introduced temporary availability issues.

Deployment verification and workflow separation were improved, although zero-downtime operation remains unverified.

---

## Project Limitations

- The current implementation supports MSFT stock only.
- Financial data depends on an external provider.
- Market observations may be delayed or incomplete.
- The platform does not guarantee exchange-level real-time data.
- Production evaluation is based on a small forecast sample.
- Ensemble superiority has not been established.
- Automated model retraining is not implemented.
- Long-term availability has not been independently verified.
- Direct daily dispatch-log confirmation remains pending.
- Zero-downtime deployment has not been demonstrated.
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
- Implement automated pipeline failure alerts.
- Improve market-session-aware data freshness indicators.
- Strengthen cloud-native scheduling observability.
- Improve application monitoring and performance.
- Introduce forecast uncertainty estimation.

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
- Continuous integration and deployment.
- Cloud identity and access management.
- Concurrency control and data consistency.
- Business intelligence and data visualization.
- Empirical model evaluation.
- End-to-end machine learning application development.

---

## Research References

1. S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.
   https://doi.org/10.1162/neco.1997.9.8.1735

2. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794, 2016.
   https://doi.org/10.1145/2939672.2939785

3. "Tackling Requirements Uncertainty in Software Projects: A Cognitive Approach," International Journal of Cognitive Computing in Engineering, 2021.

### Technical Documentation

- Azure Functions: https://learn.microsoft.com/en-us/azure/azure-functions/
- Microsoft Azure: https://learn.microsoft.com/en-us/azure/
- Power BI: https://learn.microsoft.com/en-us/power-bi/
- FastAPI: https://fastapi.tiangolo.com/
- GitHub Actions: https://docs.github.com/en/actions
- Docker: https://docs.docker.com/
- yfinance: https://ranaroussi.github.io/yfinance/
- TensorFlow: https://www.tensorflow.org/
- XGBoost: https://xgboost.readthedocs.io/

---

## Author

**Himanshu Himanshu**

Master of Science in Data Science

New Jersey Institute of Technology (NJIT)

Course: YWCC 691 — Graduate Capstone

Professor: Prabhat Vaish

Semester: Fall 2026

GitHub: [BeriHimanshu](https://github.com/BeriHimanshu)

---

## Acknowledgments

MarketPulse was developed as an individual graduate capstone project at the New Jersey Institute of Technology.

Special acknowledgment to Professor Prabhat Vaish and the academic resources that supported the development of this project.

The project utilizes open-source technologies, financial data resources, and cloud computing services to demonstrate an end-to-end financial analytics and machine learning application.

---

## Disclaimer

MarketPulse is developed for academic, educational, and research purposes.

The forecasts and financial analytics presented by the platform are generated using historical market data and machine learning models.

They should not be interpreted as financial advice or guarantees of future stock market performance.

Market data may be delayed, incomplete, or subject to external provider limitations.

Users should independently verify financial information before making investment decisions.

---

**MarketPulse — Connecting Data Engineering, Machine Learning, Cloud Computing, and Financial Analytics.**
