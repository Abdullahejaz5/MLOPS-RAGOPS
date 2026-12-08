from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    latency_ms: float


class ChunkItem(BaseModel):
    chunk_id: str
    text: str
    document_id: str
    page: int
    section: str = "General"
    score: float = 0.0


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrieveResponse(BaseModel):
    chunks: List[ChunkItem]
    sufficient_context: bool
    latency_ms: float


class CitationItem(BaseModel):
    document_id: str
    page: int
    section: str


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1)
    chunks: List[ChunkItem]
    sufficient_context: bool = True


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    citations: List[CitationItem]
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float


class IngestResponse(BaseModel):
    document_id: str
    chunks_indexed: int
    skipped_duplicates: int
    status: str
    latency_ms: float = 0.0
    error: Optional[str] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    abstained: bool
    citations: List[CitationItem]
    retrieved_contexts: List[str] = []
    timings_ms: Dict[str, Any] = {}