import asyncio
import os
import time
from typing import List
import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from common.logger import get_logger
from common.metrics import (
    INGESTION_CHUNKS_TOTAL,
    INGESTION_FAILURES_TOTAL,
    QDRANT_VECTORS_TOTAL,
    RAG_ERRORS_TOTAL,
    RAG_REQUESTS_TOTAL,
    STAGE_LATENCY_SECONDS,
)
from common.schemas import HealthResponse, IngestResponse
from services.ingestion.parser import parse_and_chunk_pdf

EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://embedding:8001/embed")
QDRANT_URLS = [u.strip() for u in os.getenv("QDRANT_URLS", "http://qdrant-node-1:6333,http://qdrant-node-2:6333").split(",") if u.strip()]
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "insurance_policies")
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "51"))
BATCH_SIZE = 32

logger = get_logger("ingestion")
app = FastAPI(title="Ingestion Service")


def get_qdrant_client() -> QdrantClient:
    last_err = None
    for url in QDRANT_URLS:
        try:
            client = QdrantClient(url=url, timeout=15.0)
            client.get_collections()
            return client
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All Qdrant nodes unreachable: {last_err}")


async def embed_with_retries(texts: List[str], request_id: str) -> List[List[float]]:
    last_err = None
    async with httpx.AsyncClient(timeout=30.0) as http:
        for attempt in range(3):
            try:
                resp = await http.post(
                    EMBEDDING_URL,
                    json={"texts": texts},
                    headers={"X-Request-ID": request_id},
                )
                resp.raise_for_status()
                return resp.json()["embeddings"]
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Embedding service failed after retries: {last_err}")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", service="ingestion")


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    chunk_size: int = Query(default=DEFAULT_CHUNK_SIZE, ge=64, le=2048),
    chunk_overlap: int = Query(default=DEFAULT_CHUNK_OVERLAP, ge=0, le=512),
):
    request_id = request.headers.get("X-Request-ID", "none")
    document_id = file.filename or "unknown.pdf"
    start = time.perf_counter()

    if not document_id.lower().endswith(".pdf"):
        INGESTION_FAILURES_TOTAL.labels(reason="invalid_extension").inc()
        RAG_REQUESTS_TOTAL.labels(service="ingestion", endpoint="/ingest", status="400").inc()
        logger.error("Rejected non-PDF upload", extra={"request_id": request_id, "error": document_id})
        return JSONResponse(
            status_code=400,
            content=IngestResponse(
                document_id=document_id,
                chunks_indexed=0,
                skipped_duplicates=0,
                status="failed",
                error="Only .pdf files are supported",
            ).model_dump(),
        )

    try:
        pdf_bytes = await file.read()
        records = await asyncio.to_thread(
            parse_and_chunk_pdf,
            pdf_bytes,
            document_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        INGESTION_FAILURES_TOTAL.labels(reason="invalid_pdf").inc()
        RAG_ERRORS_TOTAL.labels(service="ingestion", error_type="invalid_pdf").inc()
        RAG_REQUESTS_TOTAL.labels(service="ingestion", endpoint="/ingest", status="400").inc()
        logger.error(
            f"Invalid PDF '{document_id}'",
            extra={"request_id": request_id, "latency_ms": elapsed_ms, "error": str(exc)},
        )
        return JSONResponse(
            status_code=400,
            content=IngestResponse(
                document_id=document_id,
                chunks_indexed=0,
                skipped_duplicates=0,
                status="failed",
                latency_ms=elapsed_ms,
                error=str(exc),
            ).model_dump(),
        )

    try:
        qdrant = get_qdrant_client()
        all_ids = [r["point_id"] for r in records]
        existing_ids = set()
        for i in range(0, len(all_ids), 100):
            found = qdrant.retrieve(
                collection_name=COLLECTION_NAME,
                ids=all_ids[i : i + 100],
                with_payload=False,
                with_vectors=False,
            )
            existing_ids.update(str(pt.id) for pt in found)

        new_records = [r for r in records if r["point_id"] not in existing_ids]
        skipped = len(records) - len(new_records)
        if skipped:
            INGESTION_CHUNKS_TOTAL.labels(status="skipped_duplicate").inc(skipped)

        indexed = 0
        for i in range(0, len(new_records), BATCH_SIZE):
            batch = new_records[i : i + BATCH_SIZE]
            vectors = await embed_with_retries([b["text"] for b in batch], request_id)
            points = [
                PointStruct(
                    id=rec["point_id"],
                    vector=vec,
                    payload={k: v for k, v in rec.items() if k != "point_id"},
                )
                for rec, vec in zip(batch, vectors)
            ]
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
            indexed += len(points)
            INGESTION_CHUNKS_TOTAL.labels(status="indexed").inc(len(points))

        col_info = qdrant.get_collection(COLLECTION_NAME)
        if col_info.points_count is not None:
            QDRANT_VECTORS_TOTAL.set(col_info.points_count)

        elapsed_s = time.perf_counter() - start
        latency_ms = round(elapsed_s * 1000, 2)
        STAGE_LATENCY_SECONDS.labels(service="ingestion").observe(elapsed_s)
        RAG_REQUESTS_TOTAL.labels(service="ingestion", endpoint="/ingest", status="200").inc()
        logger.info(
            f"Ingested '{document_id}': indexed={indexed}, skipped={skipped}",
            extra={"request_id": request_id, "latency_ms": latency_ms},
        )
        return IngestResponse(
            document_id=document_id,
            chunks_indexed=indexed,
            skipped_duplicates=skipped,
            status="indexed",
            latency_ms=latency_ms,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        INGESTION_FAILURES_TOTAL.labels(reason="pipeline_error").inc()
        RAG_ERRORS_TOTAL.labels(service="ingestion", error_type=type(exc).__name__).inc()
        RAG_REQUESTS_TOTAL.labels(service="ingestion", endpoint="/ingest", status="500").inc()
        logger.error(
            f"Ingestion pipeline error for '{document_id}'",
            extra={"request_id": request_id, "latency_ms": elapsed_ms, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")