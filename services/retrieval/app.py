"""Retrieval service (Member 2, Task 1).

POST /retrieve: embeds the query through the Embedding service (timeout + bounded
retries), searches the distributed Qdrant collection with node failover, and
applies a similarity threshold so the pipeline can abstain when no relevant
context exists.
"""
import asyncio
import itertools
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from common.logger import get_logger
from common.metrics import (
    QDRANT_QUERY_LATENCY_SECONDS,
    QDRANT_VECTORS_TOTAL,
    RAG_ERRORS_TOTAL,
    RAG_REQUESTS_TOTAL,
    STAGE_LATENCY_SECONDS,
)
from common.schemas import ChunkItem, HealthResponse, RetrieveRequest, RetrieveResponse
from common.text_utils import clean_text

SERVICE = "retrieval"
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://embedding:8001/embed")
QDRANT_URLS = [
    u.strip().rstrip("/")
    for u in os.getenv("QDRANT_URLS", "http://qdrant-node-1:6333,http://qdrant-node-2:6333").split(",")
    if u.strip()
]
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "insurance_policies")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.60"))
# Optional instruction prefix for BGE query embeddings (empty = embed raw query).
QUERY_INSTRUCTION = os.getenv("QUERY_INSTRUCTION", "")
# Read consistency: an int (number of replicas that must answer) or majority/quorum/all.
# "1" lets reads succeed while one of the two Qdrant nodes is down.
QDRANT_READ_CONSISTENCY = os.getenv("QDRANT_READ_CONSISTENCY", "1")

EMBED_TIMEOUT_S = float(os.getenv("EMBED_TIMEOUT_S", "10"))
EMBED_MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "2"))
QDRANT_TIMEOUT_S = float(os.getenv("QDRANT_TIMEOUT_S", "3"))
RETRY_BACKOFF_S = float(os.getenv("RETRY_BACKOFF_S", "0.2"))
VECTOR_COUNT_REFRESH_S = float(os.getenv("VECTOR_COUNT_REFRESH_S", "15"))

logger = get_logger(SERVICE)
state: Dict[str, Any] = {"http": None, "refresher": None}
# Round-robin start node so read load is spread over both Qdrant nodes.
_node_cycle = itertools.cycle(range(len(QDRANT_URLS)))


class UpstreamError(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


async def refresh_vector_count_forever() -> None:
    while True:
        await update_vector_count()
        await asyncio.sleep(VECTOR_COUNT_REFRESH_S)


async def update_vector_count() -> Optional[int]:
    http: httpx.AsyncClient = state["http"]
    for url in QDRANT_URLS:
        try:
            resp = await http.get(f"{url}/collections/{COLLECTION_NAME}", timeout=QDRANT_TIMEOUT_S)
            if resp.status_code == 200:
                count = resp.json().get("result", {}).get("points_count")
                if count is not None:
                    QDRANT_VECTORS_TOTAL.set(count)
                    return count
        except Exception:
            continue
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["http"] = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
    state["refresher"] = asyncio.create_task(refresh_vector_count_forever())
    logger.info(
        f"Retrieval ready (qdrant={QDRANT_URLS}, collection={COLLECTION_NAME}, threshold={SIMILARITY_THRESHOLD})"
    )
    yield
    state["refresher"].cancel()
    await state["http"].aclose()


app = FastAPI(title="Retrieval Service", lifespan=lifespan)


async def embed_query(query: str, request_id: str) -> List[float]:
    """Call the Embedding service with a timeout and bounded retries."""
    http: httpx.AsyncClient = state["http"]
    text = f"{QUERY_INSTRUCTION}{query}" if QUERY_INSTRUCTION else query
    last_err: Optional[Exception] = None
    for attempt in range(EMBED_MAX_RETRIES + 1):
        try:
            resp = await http.post(
                EMBEDDING_URL,
                json={"texts": [text]},
                headers={"X-Request-ID": request_id},
                timeout=EMBED_TIMEOUT_S,
            )
            resp.raise_for_status()
            return resp.json()["embeddings"][0]
        except Exception as exc:
            last_err = exc
            RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type="embedding_retry").inc()
            logger.warning(
                f"Embedding call failed (attempt {attempt + 1}/{EMBED_MAX_RETRIES + 1})",
                extra={"request_id": request_id, "error": f"{type(exc).__name__}: {exc}"},
            )
            if attempt < EMBED_MAX_RETRIES:
                await asyncio.sleep(RETRY_BACKOFF_S * (2**attempt))
    raise UpstreamError("embedding_unavailable", f"Embedding service failed after retries: {last_err}")


async def search_qdrant(vector: List[float], top_k: int, request_id: str) -> List[Dict[str, Any]]:
    """Search Qdrant, failing over across nodes if one is unreachable."""
    http: httpx.AsyncClient = state["http"]
    start_idx = next(_node_cycle)
    ordered = QDRANT_URLS[start_idx:] + QDRANT_URLS[:start_idx]
    body = {"vector": vector, "limit": top_k, "with_payload": True, "with_vector": False}
    last_err: Optional[Exception] = None
    for url in ordered:
        t0 = time.perf_counter()
        try:
            resp = await http.post(
                f"{url}/collections/{COLLECTION_NAME}/points/search",
                params={"consistency": QDRANT_READ_CONSISTENCY},
                json=body,
                timeout=QDRANT_TIMEOUT_S,
            )
            resp.raise_for_status()
            QDRANT_QUERY_LATENCY_SECONDS.observe(time.perf_counter() - t0)
            return resp.json().get("result", [])
        except Exception as exc:
            last_err = exc
            RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type="qdrant_failover").inc()
            logger.warning(
                f"Qdrant node {url} failed, failing over",
                extra={"request_id": request_id, "error": f"{type(exc).__name__}: {exc}"},
            )
    raise UpstreamError("qdrant_unavailable", f"All Qdrant nodes failed: {last_err}")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", service=SERVICE)


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(payload: RetrieveRequest, request: Request):
    request_id = request.headers.get("X-Request-ID", "none")
    start = time.perf_counter()
    query = clean_text(payload.query)

    try:
        vector = await embed_query(query, request_id)
        hits = await search_qdrant(vector, payload.top_k, request_id)
    except UpstreamError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type=exc.error_type).inc()
        RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/retrieve", status="503").inc()
        logger.error(
            "Retrieval failed",
            extra={"request_id": request_id, "latency_ms": elapsed_ms, "error": str(exc)},
        )
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "error_type": exc.error_type, "request_id": request_id},
        )

    chunks = [
        ChunkItem(
            chunk_id=str(hit.get("id")),
            text=(hit.get("payload") or {}).get("text", ""),
            document_id=(hit.get("payload") or {}).get("document_id", "unknown"),
            page=int((hit.get("payload") or {}).get("page", 0) or 0),
            section=(hit.get("payload") or {}).get("section") or "General",
            score=float(hit.get("score", 0.0)),
        )
        for hit in hits
    ]
    max_score = max((c.score for c in chunks), default=0.0)
    sufficient = bool(chunks) and max_score >= SIMILARITY_THRESHOLD
    if not sufficient:
        chunks = []

    elapsed_s = time.perf_counter() - start
    latency_ms = round(elapsed_s * 1000, 2)
    STAGE_LATENCY_SECONDS.labels(service=SERVICE).observe(elapsed_s)
    RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/retrieve", status="200").inc()
    logger.info(
        f"Retrieved {len(chunks)} chunk(s), max_score={max_score:.4f}, sufficient_context={sufficient}",
        extra={
            "request_id": request_id,
            "latency_ms": latency_ms,
            "retrieved_doc_ids": [f"{c.document_id}#p{c.page}" for c in chunks],
        },
    )
    return RetrieveResponse(chunks=chunks, sufficient_context=sufficient, latency_ms=latency_ms)
