FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY common/requirements.txt /app/common/requirements.txt
COPY services/gateway/requirements.txt /app/services/gateway/requirements.txt
RUN pip install --no-cache-dir -r /app/common/requirements.txt -r /app/services/gateway/requirements.txt

COPY common /app/common
COPY services/gateway /app/services/gateway

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "services.gateway.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
