FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY common/requirements.txt /app/common/requirements.txt
COPY services/generation/requirements.txt /app/services/generation/requirements.txt
RUN pip install --no-cache-dir -r /app/common/requirements.txt -r /app/services/generation/requirements.txt

COPY common /app/common
COPY services/generation /app/services/generation

EXPOSE 8003
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')" || exit 1

CMD ["uvicorn", "services.generation.app:app", "--host", "0.0.0.0", "--port", "8003", "--no-access-log"]
