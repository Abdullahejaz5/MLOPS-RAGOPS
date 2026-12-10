FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY common/requirements.txt /app/common/requirements.txt
COPY services/embedding/requirements.txt /app/services/embedding/requirements.txt
RUN pip install --no-cache-dir -r /app/common/requirements.txt -r /app/services/embedding/requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY common /app/common
COPY services/embedding /app/services/embedding

EXPOSE 8001
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "services.embedding.app:app", "--host", "0.0.0.0", "--port", "8001"]