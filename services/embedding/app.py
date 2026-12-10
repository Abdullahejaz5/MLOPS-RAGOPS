import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sentence_transformers import SentenceTransformer

from common.logger import get_logger
from common.metrics import (
    RAG_ERRORS_TOTAL,
    RAG_REQUESTS_TOTAL,
    STAGE_LATENCY_SECONDS,
)
from common.schemas import EmbedRequest, EmbedResponse, HealthResponse
from common.text_utils import clean_text

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
logger = get_logger("embedding")
state = {"model": None, "ready": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Loading embedding model: {MODEL_NAME}")
    state["model"] = SentenceTransformer(MODEL_NAME)
    state["ready"] = True
    logger.info(f"Embedding model ready: {MODEL_NAME}")
    yield
    state["model"] = None
    state["ready"] = False


app = FastAPI(title="Embedding Service", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    if not state["ready"] or state["model"] is None:
        raise HTTPException(status_code=503, detail="Embedding model not loaded yet")
    return HealthResponse(status="ok", service="embedding")


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/embed", response_model=EmbedResponse)
def embed(payload: EmbedRequest, request: Request):
    request_id = request.headers.get("X-Request-ID", "none")
    if not state["ready"] or state["model"] is None:
        RAG_ERRORS_TOTAL.labels(service="embedding", error_type="not_ready").inc()
        raise HTTPException(status_code=503, detail="Model loading")

    start = time.perf_counter()
    try:
        cleaned = [clean_text(t) or " " for t in payload.texts]
        vectors = state["model"].encode(
            cleaned,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        elapsed_s = time.perf_counter() - start
        latency_ms = round(elapsed_s * 1000, 2)

        STAGE_LATENCY_SECONDS.labels(service="embedding").observe(elapsed_s)
        RAG_REQUESTS_TOTAL.labels(service="embedding", endpoint="/embed", status="200").inc()
        logger.info(
            f"Embedded {len(cleaned)} text(s)",
            extra={"request_id": request_id, "latency_ms": latency_ms},
        )
        return EmbedResponse(embeddings=vectors, model=MODEL_NAME, latency_ms=latency_ms)
    except Exception as exc:
        elapsed_s = time.perf_counter() - start
        RAG_ERRORS_TOTAL.labels(service="embedding", error_type=type(exc).__name__).inc()
        RAG_REQUESTS_TOTAL.labels(service="embedding", endpoint="/embed", status="500").inc()
        logger.error(
            "Embedding failed",
            extra={"request_id": request_id, "latency_ms": round(elapsed_s * 1000, 2), "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail="Embedding inference failed")