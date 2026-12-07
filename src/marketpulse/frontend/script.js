// ==========================================
// MarketPulse - Dashboard API Integration
// Version 2.2.0
// ==========================================

const REFRESH_INTERVAL = 60000;

const CHART_INTERVALS = {
    "5m": {
        label: "five-minute",
        limit: 390
    },
    "1h": {
        label: "hourly",
        limit: 100
    },
    "1d": {
        label: "daily",
        limit: 100
    }
};

let stockChart = null;
let isRefreshing = false;
let selectedInterval = "5m";
let chartRequestId = 0;
let displayedInterval = null;


// ==========================================
// Utility Functions
// ==========================================

function setText(id, value) {

    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}


function isValidNumber(value) {

    return value !== null &&
           value !== undefined &&
           value !== "" &&
           Number.isFinite(Number(value));
}


function formatCurrency(value) {

    if (!isValidNumber(value)) {
        return "--";
    }

    return new Intl.NumberFormat("en-US", {
        style: "currency",
        currency: "USD"
    }).format(Number(value));
}


function formatNumber(value) {

    if (!isValidNumber(value)) {
        return "--";
    }

    return new Intl.NumberFormat("en-US").format(
        Number(value)
    );
}


function formatPercentage(value, decimals = 2) {

    if (!isValidNumber(value)) {
        return "--";
    }

    return `${Number(value).toFixed(decimals)}%`;
}


function formatTimestamp(value) {

    if (!value) {
        return "--";
    }

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return "--";
    }

    return date.toLocaleString("en-US", {
        timeZone: "America/New_York",
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit",
        timeZoneName: "short"
    });
}


// ==========================================
// Market Data Age
// ==========================================

function getDataAge(timestamp) {

    if (!timestamp) {
        return null;
    }

    const timestampMs = new Date(timestamp).getTime();

    if (!Number.isFinite(timestampMs)) {
        return null;
    }

    const ageMs = Date.now() - timestampMs;

    if (ageMs < 0) {
        return null;
    }

    return Math.floor(ageMs / 60000);
}


function formatDataAge(minutes) {

    if (minutes === null) {
        return "Age unavailable";
    }

    if (minutes < 1) {
        return "Less than a minute old";
    }

    if (minutes < 60) {
        return `${minutes} min old`;
    }

    if (minutes < 1440) {

        const hours = Math.floor(minutes / 60);
        const remaining = minutes % 60;

        return `${hours}h ${remaining}m old`;
    }

    const days = Math.floor(minutes / 1440);
    const hours = Math.floor((minutes % 1440) / 60);

    return `${days}d ${hours}h old`;
}


// ==========================================
// API Request Handler
// ==========================================

async function fetchAPI(endpoint) {

    const controller = new AbortController();

    const timeout = setTimeout(() => {
        controller.abort();
    }, 20000);

    try {

        const response = await fetch(endpoint, {
            cache: "no-store",
            signal: controller.signal
        });

        if (!response.ok) {

            throw new Error(
                `${endpoint}: HTTP ${response.status}`
            );
        }

        return await response.json();

    } finally {

        clearTimeout(timeout);
    }
}


// ==========================================
// System Status
// ==========================================

function updateSystemStatus(online, partial = false) {

    const status = document.getElementById(
        "system-status"
    );

    status.classList.remove(
        "online",
        "offline",
        "partial"
    );

    if (online && !partial) {

        status.textContent = "● API Online";
        status.classList.add("online");

    } else if (online && partial) {

        status.textContent = "● Partial Data";
        status.classList.add("partial");

    } else {

        status.textContent = "● API Unavailable";
        status.classList.add("offline");
    }
}


// ==========================================
// Five-Minute Market Data
// ==========================================

function updateMarketData(data) {

    if (data.interval !== "5m") {

        throw new Error(
            "Unexpected market data interval."
        );
    }

    setText(
        "latest-price",
        formatCurrency(data.close)
    );

    setText(
        "market-volume",
        formatNumber(data.volume)
    );

    setText(
        "market-open",
        formatCurrency(data.open)
    );

    setText(
        "market-high",
        formatCurrency(data.high)
    );

    setText(
        "market-low",
        formatCurrency(data.low)
    );

    setText(
        "market-close",
        formatCurrency(data.close)
    );

    const timestampElement = document.getElementById(
        "market-timestamp"
    );

    const age = getDataAge(data.timestamp_utc);

    timestampElement.textContent =
        `Latest 5-min bar: ${
            formatTimestamp(data.timestamp_utc)
        } | ${formatDataAge(age)}`;

    timestampElement.classList.remove(
        "fresh",
        "delayed"
    );

    if (age !== null) {

        timestampElement.classList.add(
            age <= 15 ? "fresh" : "delayed"
        );
    }
}


// ==========================================
// AI Forecast
// ==========================================

function updateForecast(data) {

    setText(
        "predicted-price",
        formatCurrency(data.predicted_next_day_close)
    );

    const predictedReturn =
        data.predicted_next_day_return_pct;

    const returnElement = document.getElementById(
        "predicted-return"
    );

    returnElement.classList.remove(
        "positive",
        "negative",
        "neutral"
    );

    if (isValidNumber(predictedReturn)) {

        const value = Number(predictedReturn);

        returnElement.textContent =
            `${value > 0 ? "+" : ""}${value.toFixed(4)}%`;

        returnElement.classList.add(
            value > 0
                ? "positive"
                : value < 0
                    ? "negative"
                    : "neutral"
        );

    } else {

        returnElement.textContent = "--";
        returnElement.classList.add("neutral");
    }

    setText(
        "model-name",
        data.model || "--"
    );

    setText(
        "forecast-date",
        data.latest_available_date || "--"
    );

    setText(
        "lookback-days",
        data.lookback_days != null
            ? `${data.lookback_days} trading days`
            : "--"
    );

    setText(
        "forecast-timestamp",
        formatTimestamp(
            data.prediction_timestamp_utc
        )
    );
}


// ==========================================
// Model Performance
// ==========================================

function updateMetrics(data) {

    setText(
        "mae",
        formatCurrency(data.mae)
    );

    setText(
        "mape",
        formatPercentage(data.mape_pct, 4)
    );

    setText(
        "directional-accuracy",
        formatPercentage(
            data.directional_accuracy_pct
        )
    );

    setText(
        "evaluated-forecasts",
        formatNumber(data.evaluated_forecasts)
    );

    setText(
        "pending-forecasts",
        `Pending: ${
            formatNumber(data.pending_forecasts)
        }`
    );
}


// ==========================================
// Chart Timestamp Formatting
// ==========================================

function formatChartTimestamp(record, interval) {

    if (interval === "1d") {

        const tradingDate =
            record.trading_date ||
            record.timestamp_utc.slice(0, 10);

        const date = new Date(
            `${tradingDate}T00:00:00Z`
        );

        return date.toLocaleDateString("en-US", {
            timeZone: "UTC",
            year: "numeric",
            month: "short",
            day: "numeric"
        });
    }

    const date = new Date(record.timestamp_utc);

    return date.toLocaleString("en-US", {
        timeZone: "America/New_York",
        month: "short",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit"
    });
}


// ==========================================
// Interactive Stock Chart
// ==========================================

function updateStockChart(data, interval) {

    if (data.interval !== interval) {

        throw new Error(
            "Unexpected historical data interval."
        );
    }

    const records = data.records;

    if (!Array.isArray(records) || records.length === 0) {

        throw new Error(
            "No chart data available."
        );
    }

    if (typeof Chart === "undefined") {

        throw new Error(
            "Chart library unavailable."
        );
    }

    const validRecords = records.filter(
        record =>
            isValidNumber(record.close) &&
            Number(record.close) > 0 &&
            !Number.isNaN(
                new Date(record.timestamp_utc).getTime()
            )
    );

    if (validRecords.length === 0) {

        throw new Error(
            "No valid chart observations."
        );
    }

    const labels = validRecords.map(
        record => formatChartTimestamp(
            record,
            interval
        )
    );

    const prices = validRecords.map(
        record => Number(record.close)
    );

    const intervalLabel =
        CHART_INTERVALS[interval].label;

    const datasetLabel =
        `MSFT ${intervalLabel} closing price`;

    if (stockChart) {

        stockChart.data.labels = labels;

        stockChart.data.datasets[0].data = prices;

        stockChart.data.datasets[0].label =
            datasetLabel;

        stockChart.update("none");

    } else {

        const canvas = document.getElementById(
            "stock-chart"
        );

        const context = canvas.getContext("2d");

        stockChart = new Chart(context, {

            type: "line",

            data: {

                labels: labels,

                datasets: [{

                    label: datasetLabel,

                    data: prices,

                    borderColor: "#38bdf8",

                    backgroundColor:
                        "rgba(56,189,248,0.08)",

                    borderWidth: 2,

                    fill: true,

                    tension: 0,

                    pointRadius: 0,

                    pointHoverRadius: 5
                }]
            },

            options: {

                responsive: true,

                maintainAspectRatio: false,

                animation: false,

                interaction: {
                    intersect: false,
                    mode: "index"
                },

                plugins: {

                    legend: {
                        display: false
                    },

                    tooltip: {

                        backgroundColor: "#19263a",

                        titleColor: "#f1f5f9",

                        bodyColor: "#f1f5f9",

                        borderColor: "#26354a",

                        borderWidth: 1,

                        callbacks: {

                            label: function(context) {

                                return formatCurrency(
                                    context.parsed.y
                                );
                            }
                        }
                    }
                },

                scales: {

                    x: {

                        ticks: {

                            color: "#94a3b8",

                            maxTicksLimit: 10,

                            maxRotation: 0
                        },

                        grid: {
                            display: false
                        }
                    },

                    y: {

                        ticks: {

                            color: "#94a3b8",

                            callback: function(value) {

                                return formatCurrency(
                                    value
                                );
                            }
                        },

                        grid: {
                            color: "#26354a"
                        }
                    }
                }
            }
        });
    }

    displayedInterval = interval;

    setText(
        "chart-subtitle",
        `Microsoft ${intervalLabel} market data`
    );

    const timeLabel = interval === "1d"
        ? "Trading dates"
        : "Eastern Time";

    setText(
        "chart-status",
        `${validRecords.length} ${intervalLabel} observations | ${timeLabel}`
    );
}


// ==========================================
// Load Historical Chart Data
// ==========================================

async function loadStockChart(
    interval = selectedInterval
) {

    const requestId = ++chartRequestId;

    const config = CHART_INTERVALS[interval];

    if (!config) {

        throw new Error(
            "Unsupported chart interval."
        );
    }

    setText(
        "chart-status",
        `Loading ${config.label} market data...`
    );

    try {

        const endpoint =
            `/market/history?interval=${interval}&limit=${config.limit}`;

        const data = await fetchAPI(endpoint);

        // Ignore outdated responses when users
        // switch chart intervals quickly.

        if (
            requestId !== chartRequestId ||
            interval !== selectedInterval
        ) {
            return;
        }

        updateStockChart(data, interval);

    } catch (error) {

        if (
            requestId !== chartRequestId ||
            interval !== selectedInterval
        ) {
            return;
        }

        if (
            stockChart &&
            displayedInterval !== interval
        ) {

            stockChart.destroy();

            stockChart = null;

            displayedInterval = null;
        }

        setText(
            "chart-status",
            `Unable to load ${config.label} data. ${
                stockChart
                    ? "Previously displayed data may be stale."
                    : "Please try again."
            }`
        );

        console.error(
            "Chart loading failed:",
            error
        );

        throw error;
    }
}


// ==========================================
// Chart Interval Selector
// ==========================================

function initializeIntervalSelector() {

    const buttons = document.querySelectorAll(
        ".interval-selector button"
    );

    buttons.forEach(button => {

        button.addEventListener("click", async () => {

            const interval =
                button.dataset.interval;

            if (!CHART_INTERVALS[interval]) {
                return;
            }

            selectedInterval = interval;

            buttons.forEach(item => {

                item.setAttribute(
                    "aria-pressed",
                    String(
                        item.dataset.interval === interval
                    )
                );
            });

            if (
                stockChart &&
                displayedInterval !== interval
            ) {

                stockChart.destroy();

                stockChart = null;

                displayedInterval = null;
            }

            setText(
                "chart-subtitle",
                `Microsoft ${
                    CHART_INTERVALS[interval].label
                } market data`
            );

            try {

                await loadStockChart(interval);

            } catch (error) {

                console.error(
                    "Interval switch failed:",
                    error
                );
            }
        });
    });
}


// ==========================================
// Dashboard Refresh
// ==========================================

async function refreshDashboard() {

    if (isRefreshing) {
        return;
    }

    isRefreshing = true;

    const button = document.getElementById(
        "refresh-button"
    );

    const errorMessage = document.getElementById(
        "error-message"
    );

    button.disabled = true;

    button.textContent = "Refreshing...";

    errorMessage.hidden = true;

    const requests = [

        {
            name: "System health",
            endpoint: "/health",
            handler: () => {}
        },

        {
            name: "Five-minute market data",
            endpoint: "/market/latest?interval=5m",
            handler: updateMarketData
        },

        {
            name: "AI forecast",
            endpoint: "/predict",
            handler: updateForecast
        },

        {
            name: "Performance metrics",
            endpoint: "/metrics",
            handler: updateMetrics
        }
    ];

    try {

        const results = await Promise.allSettled([

            ...requests.map(async request => {

                const data = await fetchAPI(
                    request.endpoint
                );

                request.handler(data);

                return data;
            }),

            loadStockChart(selectedInterval)
        ]);

        const failed = [];

        const requestNames = [
            ...requests.map(request => request.name),
            "Stock chart"
        ];

        results.forEach((result, index) => {

            if (result.status === "rejected") {

                failed.push(
                    requestNames[index]
                );

                console.error(
                    requestNames[index],
                    result.reason
                );
            }
        });

        const healthOnline =
            results[0].status === "fulfilled" &&
            results[0].value.status === "healthy";

        updateSystemStatus(
            healthOnline,
            failed.length > 0
        );

        if (
            failed.length > 0 ||
            !healthOnline
        ) {

            errorMessage.textContent =
                `Some services are unavailable: ${
                    failed.length
                        ? failed.join(", ")
                        : "System health"
                }. Previously displayed values may be stale.`;

            errorMessage.hidden = false;
        }

        if (
            failed.length === 0 &&
            healthOnline
        ) {

            setText(
                "last-updated",
                `Dashboard refreshed: ${
                    formatTimestamp(
                        new Date().toISOString()
                    )
                }`
            );
        }

    } catch (error) {

        updateSystemStatus(false);

        errorMessage.textContent =
            "Unable to refresh dashboard data.";

        errorMessage.hidden = false;

        console.error(error);

    } finally {

        isRefreshing = false;

        button.disabled = false;

        button.textContent = "Refresh Data";
    }
}


// ==========================================
// Initialize Dashboard
// ==========================================

document.addEventListener("DOMContentLoaded", () => {

    document.getElementById("refresh-button")
        .addEventListener(
            "click",
            refreshDashboard
        );

    initializeIntervalSelector();

    refreshDashboard();

    setInterval(
        refreshDashboard,
        REFRESH_INTERVAL
    );
});