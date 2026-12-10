FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*

COPY common/requirements.txt /app/common/requirements.txt
COPY services/ingestion/requirements.txt /app/services/ingestion/requirements.txt
RUN pip install --no-cache-dir -r /app/common/requirements.txt -r /app/services/ingestion/requirements.txt

COPY common /app/common
COPY services/ingestion /app/services/ingestion

EXPOSE 8004
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8004/health')" || exit 1

CMD ["uvicorn", "services.ingestion.app:app", "--host", "0.0.0.0", "--port", "8004"]