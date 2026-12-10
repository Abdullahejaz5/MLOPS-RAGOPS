"""API Gateway (Member 2, Task 3).

Single public entrypoint:
  POST /query  -> Retrieval -> Generation, returns common.schemas.QueryResponse
  POST /ingest -> proxies a multipart PDF upload to the Ingestion service
Assigns/propagates X-Request-ID and applies concurrency limiting (backpressure):
when more than MAX_CONCURRENT_REQUESTS queries are in flight and a slot does not
free up within QUEUE_TIMEOUT_S, it answers 503 (or 429) with Retry-After instead
of piling up work and crashing.
"""
import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict

import httpx
from fastapi import FastAPI, File, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest

from common.logger import get_logger
from common.metrics import RAG_ERRORS_TOTAL, RAG_REQUESTS_TOTAL, STAGE_LATENCY_SECONDS
from common.schemas import HealthResponse, QueryRequest, QueryResponse

SERVICE = "gateway"
RETRIEVAL_URL = os.getenv("RETRIEVAL_URL", "http://retrieval:8002/retrieve")
GENERATION_URL = os.getenv("GENERATION_URL", "http://generation:8003/generate")
INGESTION_URL = os.getenv("INGESTION_URL", "http://ingestion:8004/ingest")
RETRIEVAL_TIMEOUT_S = float(os.getenv("RETRIEVAL_TIMEOUT_S", "20"))
GENERATION_TIMEOUT_S = float(os.getenv("GENERATION_TIMEOUT_S", "90"))
INGEST_TIMEOUT_S = float(os.getenv("INGEST_TIMEOUT_S", "600"))
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "32"))
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", "2"))
OVERLOAD_STATUS_CODE = int(os.getenv("OVERLOAD_STATUS_CODE", "503"))
RETRY_AFTER_S = os.getenv("RETRY_AFTER_S", "2")

GATEWAY_INFLIGHT = Gauge("gateway_inflight_requests", "Queries currently being processed by this gateway replica")
GATEWAY_CAPACITY = Gauge("gateway_max_concurrent_requests", "Configured concurrency limit of this gateway replica")

logger = get_logger(SERVICE)
state: Dict[str, Any] = {"http": None, "sem": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["http"] = httpx.AsyncClient(limits=httpx.Limits(max_connections=500, max_keepalive_connections=100))
    state["sem"] = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    GATEWAY_CAPACITY.set(MAX_CONCURRENT_REQUESTS)
    logger.info(f"Gateway ready (max_concurrent={MAX_CONCURRENT_REQUESTS}, queue_timeout_s={QUEUE_TIMEOUT_S})")
    yield
    await state["http"].aclose()


app = FastAPI(title="RAGOps API Gateway", lifespan=lifespan)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


def error_response(status: int, request_id: str, detail: str, error_type: str, headers=None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        headers=headers,
        content={"detail": detail, "error_type": error_type, "request_id": request_id},
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", service=SERVICE)


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def run_query(payload: QueryRequest, request_id: str) -> JSONResponse | QueryResponse:
    http: httpx.AsyncClient = state["http"]
    headers = {"X-Request-ID": request_id}
    start = time.perf_counter()

    # --- Retrieval ---
    t0 = time.perf_counter()
    try:
        r = await http.post(
            RETRIEVAL_URL,
            json={"query": payload.query, "top_k": payload.top_k},
            headers=headers,
            timeout=RETRIEVAL_TIMEOUT_S,
        )
    except httpx.TimeoutException as exc:
        return _upstream_failure(504, request_id, start, "retrieval_timeout", f"Retrieval timed out: {exc}")
    except httpx.TransportError as exc:
        return _upstream_failure(503, request_id, start, "retrieval_unreachable", f"Retrieval unreachable: {exc}")
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
    if r.status_code != 200:
        return _upstream_failure(503, request_id, start, "retrieval_error", f"Retrieval HTTP {r.status_code}: {r.text[:300]}")
    retrieved = r.json()

    # --- Generation ---
    t1 = time.perf_counter()
    try:
        g = await http.post(
            GENERATION_URL,
            json={
                "query": payload.query,
                "chunks": retrieved["chunks"],
                "sufficient_context": retrieved["sufficient_context"],
            },
            headers=headers,
            timeout=GENERATION_TIMEOUT_S,
        )
    except httpx.TimeoutException as exc:
        return _upstream_failure(504, request_id, start, "generation_timeout", f"Generation timed out: {exc}")
    except httpx.TransportError as exc:
        return _upstream_failure(503, request_id, start, "generation_unreachable", f"Generation unreachable: {exc}")
    generation_ms = round((time.perf_counter() - t1) * 1000, 2)
    if g.status_code != 200:
        error_type = "generation_error"
        try:
            error_type = g.json().get("error_type", error_type)
        except ValueError:
            pass
        return _upstream_failure(503, request_id, start, error_type, f"Generation HTTP {g.status_code}: {g.text[:300]}")
    generated = g.json()

    elapsed_s = time.perf_counter() - start
    total_ms = round(elapsed_s * 1000, 2)
    STAGE_LATENCY_SECONDS.labels(service=SERVICE).observe(elapsed_s)
    RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/query", status="200").inc()
    chunks = retrieved["chunks"]
    logger.info(
        f"Query answered (abstained={generated['abstained']}, chunks={len(chunks)})",
        extra={
            "request_id": request_id,
            "latency_ms": total_ms,
            "retrieved_doc_ids": [f"{c['document_id']}#p{c['page']}" for c in chunks],
        },
    )
    return QueryResponse(
        request_id=request_id,
        answer=generated["answer"],
        abstained=generated["abstained"],
        citations=generated["citations"],
        retrieved_contexts=[c["text"] for c in chunks],
        timings_ms={
            "retrieval": retrieval_ms,
            "retrieval_service": retrieved.get("latency_ms"),
            "generation": generation_ms,
            "generation_service": generated.get("latency_ms"),
            "total": total_ms,
            "input_tokens": generated.get("input_tokens", 0),
            "output_tokens": generated.get("output_tokens", 0),
            "estimated_cost_usd": generated.get("estimated_cost_usd", 0.0),
        },
    )


def _upstream_failure(status: int, request_id: str, start: float, error_type: str, detail: str) -> JSONResponse:
    elapsed_s = time.perf_counter() - start
    STAGE_LATENCY_SECONDS.labels(service=SERVICE).observe(elapsed_s)
    RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type=error_type).inc()
    RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/query", status=str(status)).inc()
    logger.error(
        "Query failed in downstream service",
        extra={"request_id": request_id, "latency_ms": round(elapsed_s * 1000, 2), "error": detail},
    )
    return error_response(status, request_id, detail, error_type, headers={"Retry-After": RETRY_AFTER_S})


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest, request: Request):
    request_id = request.state.request_id
    sem: asyncio.Semaphore = state["sem"]
    try:
        await asyncio.wait_for(sem.acquire(), timeout=QUEUE_TIMEOUT_S)
    except asyncio.TimeoutError:
        RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type="overload_rejected").inc()
        RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/query", status=str(OVERLOAD_STATUS_CODE)).inc()
        logger.warning(
            f"Backpressure: rejected query, {MAX_CONCURRENT_REQUESTS} requests already in flight",
            extra={"request_id": request_id, "error": "overloaded"},
        )
        return error_response(
            OVERLOAD_STATUS_CODE,
            request_id,
            "Gateway is overloaded, please retry later.",
            "overloaded",
            headers={"Retry-After": RETRY_AFTER_S},
        )

    GATEWAY_INFLIGHT.inc()
    try:
        return await run_query(payload, request_id)
    except Exception as exc:  # never crash the gateway on unexpected errors
        RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type=type(exc).__name__).inc()
        RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/query", status="500").inc()
        logger.error("Unhandled gateway error", extra={"request_id": request_id, "error": str(exc)})
        return error_response(500, request_id, "Internal gateway error", type(exc).__name__)
    finally:
        GATEWAY_INFLIGHT.dec()
        sem.release()


@app.post("/ingest")
async def ingest(
    request: Request,
    file: UploadFile = File(...),
    chunk_size: int | None = Query(default=None, ge=64, le=2048),
    chunk_overlap: int | None = Query(default=None, ge=0, le=512),
):
    request_id = request.state.request_id
    start = time.perf_counter()
    params = {k: v for k, v in {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}.items() if v is not None}
    content = await file.read()
    try:
        resp = await state["http"].post(
            INGESTION_URL,
            params=params,
            files={"file": (file.filename or "upload.pdf", content, file.content_type or "application/pdf")},
            headers={"X-Request-ID": request_id},
            timeout=INGEST_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type="ingestion_unreachable").inc()
        RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/ingest", status="503").inc()
        logger.error("Ingestion proxy failed", extra={"request_id": request_id, "error": str(exc)})
        return error_response(503, request_id, f"Ingestion service unavailable: {exc}", "ingestion_unreachable")

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/ingest", status=str(resp.status_code)).inc()
    logger.info(
        f"Proxied ingest of '{file.filename}' -> HTTP {resp.status_code}",
        extra={"request_id": request_id, "latency_ms": latency_ms},
    )
    try:
        body = resp.json()
    except ValueError:
        body = {"detail": resp.text[:500]}
    return JSONResponse(status_code=resp.status_code, content=body)
