FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY common/requirements.txt /app/common/requirements.txt
COPY services/retrieval/requirements.txt /app/services/retrieval/requirements.txt
RUN pip install --no-cache-dir -r /app/common/requirements.txt -r /app/services/retrieval/requirements.txt

COPY common /app/common
COPY services/retrieval /app/services/retrieval

EXPOSE 8002
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')" || exit 1

CMD ["uvicorn", "services.retrieval.app:app", "--host", "0.0.0.0", "--port", "8002", "--no-access-log"]
