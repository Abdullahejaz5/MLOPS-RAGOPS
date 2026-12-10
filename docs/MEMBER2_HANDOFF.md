# Member 2 Handoff & AI Assistant Context Guide

> **How to use this document (Member 2):**
> 1. Pull the latest `main` branch: `git pull origin main`
> 2. Copy `.env.example` to `.env` and paste your shared `GROQ_API_KEY`.
> 3. Give this entire file (`docs/MEMBER2_HANDOFF.md`) to your AI assistant (Claude / Antigravity) so it has 100% context of what Member 1 already built, all exact schemas/contracts, and everything you need to build and test.

---

## 1. Assignment Goal & Fairness Split Summary

This is **MLOps Assignment 03: Building a Scalable RAG System with RAGOps** (Insurance Policy QA over 5 UBL Insurers PDFs).  
We divided the assignment **50/50** so both members own independent microservices, distributed infrastructure, evaluation dataset creation, experimental benchmarking, and fault-tolerance testing.

### What Member 1 Has Already Completed & Pushed to `main`
- **Repository:** `https://github.com/Abdullahejaz5/MLOPS-RAGOPS.git`
- **Dataset Snapshot (`data/policies/`):** All 5 UBL Policy PDFs frozen + `data/invalid_test.pdf` for fault testing:
  1. `Domestic-Air-Travel-Policy.pdf` (text PDF, 25 chunks)
  2. `Home-Insurance-Policy.pdf` (scanned PDF -> OCR'd, 20 chunks)
  3. `Motor-Insurance-Policy.pdf` (scanned PDF -> OCR'd, 9 chunks)
  4. `Personal-Accident-Insurance-Policy.pdf` (scanned PDF -> OCR'd, 6 chunks)
  5. `Policy-Wording-ScheduleEx..pdf` (International Travel text PDF, 37 chunks)
- **Shared Package (`common/`):**
  - `common/schemas.py` — Pydantic models (`HealthResponse`, `EmbedRequest`, `EmbedResponse`, `ChunkItem`, `RetrieveRequest`, `RetrieveResponse`, `CitationItem`, `GenerateRequest`, `GenerateResponse`, `IngestResponse`, `QueryRequest`, `QueryResponse`).
  - `common/logger.py` — `get_logger(service_name)` emitting structured JSON to `stdout` (`timestamp`, `level`, `service`, `request_id`, `message`, `latency_ms`, `retrieved_doc_ids`, `error`) with automatic secret masking (`GROQ_API_KEY`, `LLM_API_KEY`, `gsk_...`).
  - `common/metrics.py` — Shared Prometheus metrics (`RAG_REQUESTS_TOTAL`, `RAG_ERRORS_TOTAL`, `STAGE_LATENCY_SECONDS`, `QDRANT_QUERY_LATENCY_SECONDS`, `QDRANT_VECTORS_TOTAL`, `INGESTION_CHUNKS_TOTAL`, `INGESTION_FAILURES_TOTAL`, `RAG_TOKENS_TOTAL`, `RAG_LLM_COST_USD_TOTAL`).
  - `common/text_utils.py` — `clean_text(text)` for identical text normalization across ingestion and querying.
- **Distributed Qdrant Cluster (`infra/qdrant/init_qdrant.py`, `docker-compose.m1.yml`):**
  - 2-node Qdrant cluster (`qdrant-node-1` on `:6333`, `qdrant-node-2` on `:6343` host / `:6333` internal) with persistent volumes (`qdrant_data_1`, `qdrant_data_2`).
  - Collection `insurance_policies` configured with `size=384`, `distance=Cosine`, `shard_number=2`, `replication_factor=2`, `write_consistency_factor=1`.
  - Stored payload fields on every point: `text`, `document_id`, `source_file`, `page`, `section`, `chunk_index`, `chunk_hash`.
- **`Embedding` Service (`services/embedding/`):**
  - Stateless FastAPI service on internal port `8001` running `BAAI/bge-small-en-v1.5` (384-dim normalized embeddings).
  - Endpoints: `GET /health`, `GET /metrics`, `POST /embed`.
- **`Ingestion` Service (`services/ingestion/`):**
  - Offline FastAPI service on internal port `8004` (host `8005` in `docker-compose.m1.yml`) with PyMuPDF + `tesseract-ocr` fallback for scanned PDFs, `tiktoken` (`cl100k_base`) token chunking, SHA-256 + UUIDv5 deduplication, and resilient error handling on invalid PDFs.
  - Endpoints: `GET /health`, `GET /metrics`, `POST /ingest`.
- **Member 1 Fault Tests (`fault_tests/run_m1_fault_tests.py`, `fault_tests/m1_results.txt`):**
  - Completed Fault Tests **#2 (Qdrant node failure)**, **#4 (Invalid PDF)**, **#5 (Duplicate PDF)**, and **#1 (Embedding replica kill)**.
- **Member 1 RAG Evaluation (`evaluation/`):**
  - `evaluation/questions_m1.json`: 25 verified Q&As complete and validated (`8` `simple_factual`, `5` `complex_conditional`, `5` `cross_document`, `2` `exclusions_limitations`, `3` `unanswerable`, `2` `irrelevant`).
  - `evaluation/evaluate_ragas.py`: Automated Ragas + Groq script ready to query `POST http://localhost:8000/query` once Member 2 builds the online pipeline.

---

## 2. Strict Rules & Contracts for Member 2's AI Assistant

1. **Do NOT overwrite or break Member 1's existing files:**
   - Leave `common/`, `services/embedding/`, `services/ingestion/`, `infra/qdrant/`, `data/`, and `evaluation/questions_m1.json` intact (unless a small agreed fix is needed).
2. **Reuse `common/` in every new Python service (`retrieval`, `generation`, `gateway`):**
   - Import request/response models from `common.schemas`.
   - Use `get_logger("<service_name>")` from `common.logger`.
   - Use the Prometheus metrics from `common.metrics` and expose `GET /metrics` and `GET /health` on every service.
   - Propagate `X-Request-ID` header across all service calls (`Gateway -> Retrieval`, `Gateway -> Generation`, `Retrieval -> Embedding`).
3. **Environment variables (`.env.example` already defines these):**
   - `LLM_PROVIDER=groq`
   - `GROQ_API_KEY=...` (never hardcode or log!)
   - `LLM_MODEL=openai/gpt-oss-20b` (or configured model from env)
   - `MOCK_LLM=false` (`true` during infrastructure load testing)
   - `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`
   - `QDRANT_URLS=http://qdrant-node-1:6333,http://qdrant-node-2:6333`
   - `COLLECTION_NAME=insurance_policies`
4. **CRITICAL Gateway Response Contract (`POST /query` on `:8000`):**
   - Member 1's `evaluation/evaluate_ragas.py` sends `{"query": "...", "top_k": 5}` to `POST http://localhost:8000/query` and expects `common.schemas.QueryResponse`:
     ```json
     {
       "request_id": "uuid",
       "answer": "...",
       "abstained": false,
       "citations": [{"document_id": "...", "page": 1, "section": "..."}],
       "retrieved_contexts": ["chunk text 1", "chunk text 2"],
       "timings_ms": {"retrieval": 45.2, "generation": 520.1, "total": 570.0}
     }
     ```
   - **Make sure `retrieved_contexts` is populated with the list of chunk `text` strings returned by Retrieval**, otherwise Ragas cannot compute Faithfulness/Context Precision/Context Recall!

---

## 3. Member 2's Complete Task List (Build in This Order)

### Task 1: Build `Retrieval` Service (`services/retrieval/`)
- **Port:** `8002` (`GET /health`, `GET /metrics`, `POST /retrieve`)
- **Behavior:**
  - Receives `RetrieveRequest(query, top_k)`.
  - Calls `EMBEDDING_URL` (`http://embedding:8001/embed`, or Nginx upstream when scaled) with timeout + bounded retries (e.g., 2 retries).
  - Queries Qdrant across `QDRANT_URLS` with failover (if `qdrant-node-1` is down, falls back to `qdrant-node-2`) and read consistency permitting 1 node failure (`consistency=1` or default majority).
  - **Abstention Threshold:** Check top chunk similarity score against `SIMILARITY_THRESHOLD` (e.g., `0.45`, configurable via env). If no chunks or max score < threshold, return `sufficient_context=False` and `chunks=[]`.
  - Records `QDRANT_QUERY_LATENCY_SECONDS`, `QDRANT_VECTORS_TOTAL`, `STAGE_LATENCY_SECONDS(service="retrieval")`, `RAG_REQUESTS_TOTAL`, and logs `retrieved_doc_ids` (`[f"{doc_id}#p{page}", ...]`) in structured JSON.
- **Files:** `services/retrieval/app.py`, `services/retrieval/requirements.txt`, `services/retrieval/Dockerfile`.

### Task 2: Build `Generation` Service (`services/generation/`)
- **Port:** `8003` (`GET /health`, `GET /metrics`, `POST /generate`)
- **Behavior:**
  - Receives `GenerateRequest(query, chunks, sufficient_context)`.
  - If `sufficient_context` is `False` or `chunks` is empty: **abstain immediately** without calling Groq:
    - `answer = "Insufficient information in the policy documents to answer this question."`, `abstained = True`, `citations = []`.
  - If `MOCK_LLM=true`: simulate ~150ms delay and return a deterministic mock grounded answer + citations from `chunks` + mock token counts (used separately for Section 8 infrastructure load testing without hitting Groq rate limits).
  - Otherwise, call **Groq API** (`GROQ_API_KEY`, `LLM_MODEL` from env) with a strict grounded system prompt:
    - Answer ONLY from provided chunks; cite `[document_id, page, section]`.
    - If chunks do not contain the answer, explicitly abstain (`abstained=True`).
  - Implement **timeout** (e.g., `15s`) + **bounded retries** (max 2 retries with backoff). On persistent failure/unavailable LLM API, log the failure, increment `RAG_ERRORS_TOTAL`, and return graceful **HTTP 503** JSON response (never crash).
  - Record `RAG_TOKENS_TOTAL` (`input` / `output`), `RAG_LLM_COST_USD_TOTAL`, and `STAGE_LATENCY_SECONDS(service="generation")`.
- **Files:** `services/generation/app.py`, `services/generation/requirements.txt`, `services/generation/Dockerfile`.

### Task 3: Build `API Gateway` (`services/gateway/`) & `Nginx` Load Balancer (`infra/nginx/`)
- **API Gateway (`services/gateway/`):**
  - Port `8000` (`GET /health`, `GET /metrics`, `POST /query`, `POST /ingest`).
  - Generates UUID `X-Request-ID` per request (if not supplied) and forwards it to all downstream calls.
  - Orchestrates `POST /query`: calls `Retrieval` -> `Generation`, records total latency (`STAGE_LATENCY_SECONDS(service="gateway")`), and returns `QueryResponse` (including `retrieved_contexts` and `timings_ms`).
  - Proxies `POST /ingest` (multipart PDF upload) to `INGESTION_URL` so users/clients have one unified API entrypoint.
  - Implements **concurrency limiting / backpressure** (e.g., `asyncio.Semaphore` with `MAX_CONCURRENT_REQUESTS` env var, returning HTTP `429` or `503` with `Retry-After` under overload instead of crashing).
- **Nginx (`infra/nginx/nginx.conf`):**
  - Reverse proxy & load balancer in front of scaled replicas (`gateway`, `embedding`, `retrieval`, `generation`) using Docker internal DNS (`resolver 127.0.0.11 valid=5s;`) and passive health checks (`max_fails=2 fail_timeout=5s`) so failed replicas are automatically routed around!
  - Expose external entrypoint (e.g., port `80` or `8000` on Nginx -> `gateway` replicas).

### Task 4: Build Monitoring, Centralized Logging & 3 Alerts (`infra/`)
- **Prometheus (`infra/prometheus/prometheus.yml`):**
  - Scrape `/metrics` from `gateway`, `embedding`, `retrieval`, `generation`, `ingestion`, `qdrant-node-1:6333/metrics`, `qdrant-node-2:6333/metrics`, and **cAdvisor** (container CPU & memory usage).
- **Alert Rules (`infra/prometheus/alert_rules.yml`):**
  - Configure at least these **3 required alerts** (and connect to Alertmanager or Grafana Alerting):
    1. `HighQueryLatency`: P95 end-to-end query latency > `3s` (or appropriate threshold) for `1m`.
    2. `HighErrorRate`: 5xx error rate > `5%` over `2m`.
    3. `ServiceUnavailable`: `up == 0` for any RAG service for `30s`.
- **Loki + Promtail (`infra/loki/`):**
  - Promtail collects Docker container `stdout` JSON logs, parses `service`, `level`, `request_id`, `latency_ms`, `error`, and ships them to Loki.
- **Grafana (`infra/grafana/`):**
  - Auto-provision Prometheus and Loki datasources + export dashboard JSONs covering **all 10 required metrics** from Section 6:
    1. Request throughput (RPS)
    2. End-to-end latency
    3. P50, P95, P99 latency distribution
    4. Embedding / Retrieval / LLM stage latency
    5. Error rate (%)
    6. CPU and memory utilization per service (cAdvisor)
    7. Input & output token consumption
    8. Ingestion throughput (chunks/sec)
    9. Qdrant vector count, query latency, storage utilization
    10. Estimated LLM API cost
  - Include a Loki log explorer panel (filterable by `request_id` / `service` / errors) and Alert status panel.

### Task 5: Create Master `docker-compose.yml`
- Combine Member 1's services (`qdrant-node-1`, `qdrant-node-2`, `embedding`, `ingestion`) + a `qdrant-init` one-shot container running `infra/qdrant/init_qdrant.py` + Member 2's services (`retrieval`, `generation`, `gateway`, `nginx`, `prometheus`, `alertmanager`, `loki`, `promtail`, `cadvisor`, `grafana`).
- **Requirements:**
  - Single-command startup after `.env` setup: `docker compose up --build -d`
  - Do NOT hardcode fixed host port collisions on scalable services (`embedding`, `retrieval`, `generation`, `gateway`) so `docker compose up -d --scale gateway=4 --scale retrieval=4 --scale generation=4 --scale embedding=4` works cleanly behind Nginx!
  - Set `deploy.resources.limits` (CPU/RAM) separating offline `ingestion` from online services so ingestion does not starve online query latency.

### Task 6: Author Member 2's 25 Evaluation Questions (`evaluation/questions_m2.json`)
- Inspect `data/policies/` (or query Qdrant / `evaluation/search_qdrant.py`) and write **25 new, non-overlapping questions** with verified ground truths and `(document_id, page, section)` citations matching these exact counts:
  - `simple_factual`: **7**
  - `complex_conditional`: **5**
  - `cross_document`: **5**
  - `exclusions_limitations`: **3**
  - `unanswerable`: **2** (`should_abstain: true`)
  - `irrelevant`: **3** (`should_abstain: true`)
- Use the exact same JSON schema as `evaluation/questions_m1.json` (IDs `m2_01` through `m2_25`). Together, `questions_m1.json` + `questions_m2.json` form the required **50+ question evaluation set**.

### Task 7: Run Section 8 Load Testing & Scalability Evaluation (`load_tests/`)
- Write Locust (`load_tests/locustfile.py`) or k6 script sending realistic queries from the UBL policy set to `POST /query`.
- Run the **15-cell matrix** comparing **1, 2, and 4 replicas** of the stateless services under:
  - Baseline (`1` user), Light (`10`), Moderate (`25`), High (`50`), Peak (`100`).
- **Important:** Run the full 15-cell scaling matrix with `MOCK_LLM=true` to benchmark pure infrastructure scaling, AND run a smaller documented real-Groq end-to-end test, explicitly documenting Groq's RPM/TPM rate limits (never mix simulated and real LLM numbers together!).
- Save CSVs and generate **comparative graphs** (`load_tests/plot_load_results.py`) showing Throughput (RPS), Average & P95 latency, Error rate, and CPU/Memory across 1 vs 2 vs 4 replicas.

### Task 8: Run Member 2's 3 Fault-Tolerance Tests (`fault_tests/`)
Capture terminal outputs, HTTP responses, Loki logs, and Grafana alert screenshots for:
- **Test #3 — LLM API Unavailable:** Point `generation` to an invalid `GROQ_API_KEY` or unreachable base URL → verify bounded retries, graceful HTTP 503 response, and structured error in Loki.
- **Test #6 — High Concurrent Load:** Hammer with 100+ concurrent users → verify Nginx load balancing, Gateway backpressure (`429`/`503`), zero container crashes, and Prometheus `HighQueryLatency` / `HighErrorRate` alert firing.
- **Test #7 — Relevant Context Unavailable:** Query `"What is the price of Bitcoin today?"` and `"Does travel insurance cover damage to a spacecraft?"` → verify `abstained: true` with no hallucination.

---

## 4. Merge & Final Steps Together (After Member 2 Pushes)
Once Member 2 pushes all of the above to `main`:
1. Both verify `docker compose up --build -d` works cleanly from scratch.
2. Member 1 runs `evaluation/evaluate_ragas.py` across Chunk Size (`256 / 512 / 1024`), Overlap (`0% / 10% / 20%`), and Top-K (`3 / 5 / 10`) on the integrated system.
3. Both combine results into `README.md`, Architecture Diagram, and the Technical Report (each documenting their own components clearly for individual grading).
