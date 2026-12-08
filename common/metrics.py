from prometheus_client import Counter, Gauge, Histogram

RAG_REQUESTS_TOTAL = Counter(
    "rag_requests_total",
    "Total requests handled by RAG services",
    ["service", "endpoint", "status"],
)

RAG_ERRORS_TOTAL = Counter(
    "rag_errors_total",
    "Total errors encountered by RAG services",
    ["service", "error_type"],
)

STAGE_LATENCY_SECONDS = Histogram(
    "stage_latency_seconds",
    "Processing latency in seconds per service stage",
    ["service"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

QDRANT_QUERY_LATENCY_SECONDS = Histogram(
    "qdrant_query_latency_seconds",
    "Qdrant vector search latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

QDRANT_VECTORS_TOTAL = Gauge(
    "qdrant_vectors_total",
    "Total number of vectors stored in Qdrant collection",
)

INGESTION_CHUNKS_TOTAL = Counter(
    "ingestion_chunks_total",
    "Total chunks processed by ingestion",
    ["status"],  # indexed | skipped_duplicate
)

INGESTION_FAILURES_TOTAL = Counter(
    "ingestion_failures_total",
    "Total failed document ingestions",
    ["reason"],
)

RAG_TOKENS_TOTAL = Counter(
    "rag_tokens_total",
    "Total LLM tokens consumed",
    ["type"],  # input | output
)

RAG_LLM_COST_USD_TOTAL = Counter(
    "rag_llm_cost_usd_total",
    "Estimated cumulative LLM API cost in USD",
)