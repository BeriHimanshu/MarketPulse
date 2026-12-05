FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV TF_NUM_INTRAOP_THREADS=2
ENV TF_NUM_INTEROP_THREADS=2
ENV OMP_NUM_THREADS=2

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ /app/src/
COPY artifacts/ /app/artifacts/
COPY data/MSFT_stock_data.csv /app/data/MSFT_stock_data.csv

EXPOSE 8000

CMD ["uvicorn", "marketpulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
