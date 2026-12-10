# Technical Report — Scalable RAG System with RAGOps (Assignment 03)

**Team:** Group of 2 (Member 1 & Member 2)  
**Domain:** Insurance Policy Question-Answering System (UBL Insurers Policy Wordings)  
**Deployment:** Single-command Docker Compose (`docker compose up --build -d`)

---

## 1. Executive Summary & Team Contributions

This project implements a production-oriented Retrieval-Augmented Generation (RAG) system designed around **RAGOps** principles: decoupled offline/online pipelines, distributed vector storage with sharding and replication, horizontal service scaling behind a dynamic Nginx load balancer, full Prometheus/Grafana/Loki observability with alerting, automated Ragas quality evaluation across 50 verified questions, Locust load benchmarking (1/2/4 replicas), and 7 fault-tolerance tests.

- **Member 1 Contributions:** Shared `common/` package (Pydantic contracts, secret-masking JSON logger, Prometheus helpers, shared text normalization), 2-node distributed Qdrant cluster (`shard_number=2`, `replication_factor=2`), stateless `Embedding` service (`BAAI/bge-small-en-v1.5`), offline `Ingestion` service (PyMuPDF + Tesseract OCR fallback, `cl100k_base` token chunking, SHA-256 + UUIDv5 deduplication), 25 verified Q&As (`evaluation/questions_m1.json`), automated Ragas + Groq evaluation & ablation experiments (`evaluation/`), and Fault Tests #1, #2, #4, #5.
- **Member 2 Contributions:** Online `Retrieval`, `Generation`, and `API Gateway` services, Nginx dynamic DNS load balancing, master `docker-compose.yml` (17 containers with offline/online resource isolation), Prometheus + Alertmanager + Grafana + Loki + Promtail + cAdvisor/docker-stats observability stack, threshold calibration (`0.60`), 25 verified Q&As (`evaluation/questions_m2.json`), Locust 1/2/4 replica scalability evaluation (`load_tests/`), and Fault Tests #3, #6, #7.

---

## 2. System Architecture

![System Architecture](images/architecture_diagram.png)

### 2.1 Offline Pipeline — Ingestion & Distributed Vector Storage (Member 1)
1. **PDF Parsing & OCR Fallback (`services/ingestion/parser.py`):** Uses PyMuPDF (`fitz`) to extract text page-by-page alongside heuristic section heading detection. Inspection of the frozen UBL dataset revealed that 3 of the 5 policy PDFs (`Home-Insurance-Policy.pdf`, `Motor-Insurance-Policy.pdf`, `Personal-Accident-Insurance-Policy.pdf`) are scanned image-only documents; pages yielding empty text automatically trigger `tesseract-ocr` (`200 DPI` rasterization via Pillow + `pytesseract`).
2. **Preprocessing & Token Chunking (`common/text_utils.py`):** Both offline ingestion and online retrieval apply `clean_text()` (null-byte removal and whitespace normalization) and identical `BAAI/bge-small-en-v1.5` normalized embeddings (384 dimensions). Chunks are split using `tiktoken` (`cl100k_base`) with configurable `chunk_size` and `chunk_overlap`.
3. **Deduplication & Incremental Indexing (`services/ingestion/app.py`):** Each chunk generates a SHA-256 `chunk_hash` and deterministic UUIDv5 `point_id` (`document_id:page:chunk_idx:chunk_hash`). Before embedding, ingestion queries Qdrant for existing IDs and skips duplicates, enabling safe incremental re-runs without inflating vector counts or interrupting online queries. OCR runs in `asyncio.to_thread` so `/health` remains responsive under heavy ingestion.
4. **Distributed Qdrant Cluster (`infra/qdrant/init_qdrant.py`):** Two peer nodes (`qdrant-node-1`, `qdrant-node-2`) run in cluster mode (`QDRANT__CLUSTER__ENABLED=true`) backed by persistent Docker volumes (`qdrant_data_1`, `qdrant_data_2`). Collection `insurance_policies` uses `shard_number=2`, `replication_factor=2`, and `write_consistency_factor=1` so read queries continue seamlessly if one node fails.

### 2.2 Online Pipeline — Query Processing & Gateway (Member 2)
1. **API Gateway (`services/gateway/app.py`):** Single entrypoint (`POST /query`, `POST /ingest`, `GET /health`, `GET /metrics`). Assigns and propagates `X-Request-ID` across every hop and enforces concurrency backpressure (`asyncio.Semaphore(32)` per replica with `QUEUE_TIMEOUT_S=2`, returning fast `503 + Retry-After` on saturation).
2. **Retrieval (`services/retrieval/app.py`):** Embeds queries via the Nginx Embedding LB (`10s` timeout, 2 retries), searches Qdrant with round-robin node selection and automatic failover (`consistency=1`), and applies a calibrated cosine similarity threshold (`SIMILARITY_THRESHOLD=0.60`).
3. **Generation (`services/generation/app.py`):** Implements a **two-layer abstention strategy**: off-topic queries below `0.60` abstain immediately at Retrieval with `0` LLM tokens spent, while in-domain unanswerable queries reaching `Generation` are strictly constrained by a JSON-mode system prompt referencing numbered excerpts (`openai/gpt-oss-20b` via Groq API, `temperature=0`). Citations are reconstructed deterministically from chunk metadata using the LLM's returned excerpt indices. Includes `15s` timeout, 2 bounded retries honoring `Retry-After`, graceful `503` degradation, and `MOCK_LLM=true` mode for infrastructure load benchmarking.

---

## 3. Containerization, Scaling & Resource Isolation

- **Master Deployment (`docker-compose.yml`):** Starts 17 containers via `docker compose up --build -d`, including `qdrant-init` and idempotent `data-loader`.
- **Dynamic Load Balancing (`infra/nginx/nginx.conf`):** Uses Docker's embedded DNS (`resolver 127.0.0.11 valid=5s` + `resolve`) with `least_conn` and passive health checks (`max_fails=2 fail_timeout=5s`). Stateless services publish no conflicting host ports, allowing instant scaling via `docker compose up -d --scale gateway=4 --scale retrieval=4 --scale generation=4 --scale embedding=4`.
- **Workload Isolation:** Offline `ingestion` is capped at `1 CPU / 1 GB` separately from online services (`0.5 CPU / 256 MB` for `gateway`, `retrieval`, `generation`; `1 CPU / 1 GB` for `embedding`), ensuring background OCR/indexing does not starve online query latency.

---

## 4. Monitoring, Centralized Logging & Alerting

- **Prometheus & Grafana (`infra/prometheus/`, `infra/grafana/`):** Scrapes all service replicas via DNS service discovery, Qdrant node metrics, cAdvisor, and `docker-stats-exporter` (fallback for Docker Desktop containerd snapshotter hosts). The auto-provisioned Grafana dashboard visualizes all 10 required metrics: RPS, average latency, P50/P95/P99 latency, per-stage latencies, error rates, CPU/memory per service, input/output tokens, ingestion throughput, Qdrant vector count/latency/storage, and estimated LLM cost.
- **Centralized Logging (`infra/loki/`):** Promtail parses JSON `stdout` logs, indexing `service` and `level` as labels and `request_id` / `latency_ms` as structured metadata for end-to-end request tracing. API keys (`gsk_...`) are masked by `common/logger.py`.
- **Alert Rules (`infra/prometheus/alert_rules.yml`):** `HighQueryLatency` (P95 > 3s for 1m), `HighErrorRate` (5xx > 5% over 2m for 30s), `ServiceUnavailable` (`up == 0` for 30s), plus `ServiceAbsent`.

---

## 5. Dataset & 50-Question Evaluation Benchmark

Five frozen UBL Insurers policy PDFs in `data/policies/` (`97` total chunks at default `512/51`):
- `Domestic-Air-Travel-Policy.pdf` (25 chunks)
- `Home-Insurance-Policy.pdf` (20 chunks, OCR)
- `Motor-Insurance-Policy.pdf` (9 chunks, OCR)
- `Personal-Accident-Insurance-Policy.pdf` (6 chunks, OCR)
- `Policy-Wording-ScheduleEx..pdf` (37 chunks)

Golden evaluation set (`evaluation/questions_m1.json` + `evaluation/questions_m2.json`, **50 verified questions** with ground truths and `(document_id, page, section)` references):
- `simple_factual`: **15** (8 M1 + 7 M2)
- `complex_conditional`: **10** (5 M1 + 5 M2)
- `cross_document`: **10** (5 M1 + 5 M2)
- `exclusions_limitations`: **5** (2 M1 + 3 M2)
- `unanswerable`: **5** (3 M1 + 2 M2, expected `abstained: true`)
- `irrelevant`: **5** (2 M1 + 3 M2, expected `abstained: true`)

---

## 6. Automated RAG Quality Evaluation & Experiments (Section 7 — Member 1)

Evaluation was executed against the live integrated Gateway (`POST /query`) using `evaluation/evaluate_ragas.py` and `evaluation/plot_experiments.py` over the 50-question golden dataset (`questions_m1.json` + `questions_m2.json`).

### 6.1 Full 50-Question Baseline Evaluation (`chunk_size=512, overlap=51, top_k=5`)
- **Abstention Accuracy (Unanswerable + Irrelevant, n=10):** **100.00%** (`10/10` accurately abstained; off-topic queries blocked at retrieval threshold `0.60` in `0.24–0.38s` with `0` LLM tokens; in-domain unanswerable queries abstained by the grounded Groq prompt in `0.58–2.37s`).
- **Answerable Queries (n=40):** `29/40` (`72.5%`) answered directly with citations, while `11/40` were conservatively abstained when dense retrieval missed key pages (e.g., scanned `Home-Insurance-Policy.pdf` clauses lacking the literal phrase `"home insurance"`, or `Motor-Insurance-Policy.pdf` Page 1 ranking below Page 2 at `top_k=5`).
- **Operational Totals (all 50 queries):** `1.942s` average end-to-end latency, `2,509.2` average input tokens per answerable query, `$0.010546` total estimated Groq API cost.

### 6.2 Ragas Quality Metrics Across Configurations (Stratified Ablation Subset)
Evaluated on the stratified subset (`m1_01`, `m1_05`, `m1_14`, `m2_08`, `m1_21`, `m1_24` covering Motor, Home, Domestic Travel, International Travel, and abstention) using `ServiceEmbeddings` (`BAAI/bge-small-en-v1.5`) and Groq judges (`openai/gpt-oss-120b` for `k=3`/`k=5`, `openai/gpt-oss-20b` for `256`):

| Config | Chunk Size | Overlap | Top-K | Chunks | Faithfulness | Relevancy | Precision | Recall | Correctness | Abstention | Avg Latency (s) | Avg Input Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Config A (`chunk256_ov10_k5`) | 256 | 26 (10%) | 5 | 165 | 0.0000 | 0.5978 | 0.5625 | 0.0000 | 0.1326 | 100.00% | 1.11 | 1,618 |
| Config B (`chunk512_ov10_k3`) | 512 | 51 (10%) | 3 | 97 | 0.6667 | 0.3845 | 0.2500 | 0.5000 | 0.7279 | 100.00% | 1.71 | 1,574 |
| Config C (`chunk512_ov10_k5`) | 512 | 51 (10%) | 5 | 97 | 0.6562 | 0.6858 | 0.5500 | 0.5000 | 0.4511 | 100.00% | 1.91 | 2,561 |

### 6.3 Cross-Parameter Operational Comparison (Chunk Size, Overlap & Top-K)
Live Gateway measurements across 6 parameter configurations (`chunk_size` ∈ {256, 512, 1024}, `overlap` ∈ {0%, 10%}, `top_k` ∈ {3, 5, 10}):

| Configuration | Chunk Size | Overlap | Top-K | Total Chunks | Answerable Answered | Abstention Acc | Avg Latency (s) | Avg Input Tokens | Total Cost ($) |
|---|---|---|---|---|---|---|---|---|---|
| `chunk256_ov10_k5` | 256 | 26 (10%) | 5 | 165 | 2/4 (50%) | 100.0% | 0.976 | 1,617.8 | 0.000784 |
| `chunk512_ov10_k3` | 512 | 51 (10%) | 3 | 97 | 3/4 (75%) | 100.0% | 1.322 | 1,574.5 | 0.000775 |
| `chunk512_ov10_k5` | 512 | 51 (10%) | 5 | 97 | 3/4 (75%) | 100.0% | 1.463 | 2,561.2 | 0.001136 |
| `chunk512_ov10_k10` | 512 | 51 (10%) | 10 | 97 | **4/4 (100%)** | 100.0% | 1.200 | 4,655.2 | 0.002009 |
| `chunk512_ov0_k5` | 512 | 0 (0%) | 5 | 97 | 3/4 (75%) | 100.0% | 1.366 | 2,646.5 | 0.001170 |
| `chunk1024_ov10_k5` | 1024 | 102 (10%) | 5 | 67 | 3/4 (75%) | 100.0% | 1.873 | 3,206.8 | 0.001377 |

![RAG Experiments Comparison](../evaluation/results/ragas_experiments_comparison.png)

### 6.4 Trade-Off Discussion
1. **Chunk Size (`256` vs `512` vs `1024` tokens):**
   - `256` tokens expanded the index to `165` chunks, fragmenting multi-clause insurance rules and causing both `m1_01` (Motor risks) and `m1_05` (Home deductibles) to fail retrieval (`0.0` Context Recall, `0.1326` Answer Correctness), despite lower latency (`0.976s`) and tokens (`1,618`).
   - `512` tokens (`97` chunks) balanced semantic coherence and precision (`0.6858` Answer Relevancy at `k=5`).
   - `1024` tokens compressed the index to `67` chunks, raising input tokens to `3,207` (`+25%` cost) and latency to `1.873s`, while still hitting dense-ranking dilution on long policies.
2. **Top-K (`3` vs `5` vs `10`):**
   - `k=3` minimized cost (`1,574.5` input tokens, `$0.000775`) and achieved `0.7279` Answer Correctness on retrieved clauses, but had lower Context Precision (`0.25`) and missed Motor Policy Page 1 (`m1_01`).
   - `k=5` improved Answer Relevancy (`0.6858`) and Context Precision (`0.55`).
   - `k=10` **rescued `m1_01`**, achieving **100% (4/4) answerable coverage**, at the expense of **2.96× higher input tokens** (`4,655.2`) and `2.59×` cost (`$0.002009`). On Groq's free tier (`8,000 TPM` / `200,000 TPD`), `k=10` also triggers per-request `413` payload limits during heavy multi-chunk Ragas `Faithfulness` judging (`8,067 > 8,000` tokens).
3. **Chunk Overlap (`0%` vs `10%`):** Because most individual policy pages fit near 1–2 chunks (`97` total chunks for both `0%` and `10%` overlap), moving from `0%` to `10%` overlap yielded identical `3/4` answerable coverage with slightly smoother boundary continuity, confirming that `chunk_size=512, overlap=10%, top_k=5` (or `top_k=8–10` with reranking) is the optimal operating point.

---

## 7. Load Testing & Scalability Evaluation (Section 8 — Member 2)

Detailed methodology, raw Locust CSVs, and graphs are in `load_tests/results/` and `docs/MEMBER2_REPORT.md`.

### 7.1 Infrastructure Scaling Matrix (`MOCK_LLM=true`, 15 cells)
| Replicas | Users | Throughput (RPS) | Avg Latency (ms) | P95 Latency (ms) | Error % | CPU (% core) | Memory (MiB) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.84 | 214.7 | 260 | 0.0 | 7.8 | 758.0 |
| 1 | 10 | 7.38 | 292.4 | 620 | 0.0 | 61.5 | 765.4 |
| 1 | 25 | 7.32 | 2,313.5 | 3,000 | 0.0 | 116.9 | 780.8 |
| 1 | 50 | 7.92 | 5,015.6 | 6,700 | 4.23 | 122.8 | 813.8 |
| 1 | 100 | 21.15* | 3,416.0 | 6,400 | 62.03 | 133.9 | 839.9 |
| 2 | 1 | 0.81 | 208.0 | 270 | 0.0 | 25.8 | 1,571.2 |
| 2 | 10 | 7.79 | 260.8 | 420 | 0.0 | 68.5 | 1,578.0 |
| 2 | 25 | 15.63 | 565.1 | 1,200 | 0.0 | 233.1 | 1,585.8 |
| 2 | 50 | 16.06 | 2,006.8 | 2,800 | 0.0 | 240.7 | 1,604.5 |
| 2 | 100 | 16.21 | 4,887.0 | 6,300 | 4.12 | 251.6 | 1,619.7 |
| 4 | 1 | 0.81 | 227.4 | 300 | 0.0 | 19.4 | 2,660.2 |
| 4 | 10 | 7.53 | 269.9 | 450 | 0.0 | 88.1 | 2,654.8 |
| 4 | 25 | 17.18 | 395.9 | 840 | 0.0 | 297.6 | 2,647.5 |
| 4 | 50 | 15.98 | 2,012.5 | 5,300 | 0.0 | 453.3 | 2,657.1 |
| 4 | 100 | 23.52 | 3,093.2 | 4,600 | 0.0 | 485.9 | 2,682.4 |

*\*1-replica 100-user RPS includes fast 503 backpressure rejections.*

![Scalability Comparison](../load_tests/results/scalability_mock.png)

### 7.2 Real Groq End-to-End Baseline & Rate Limits
- Measured on Groq `openai/gpt-oss-20b` (account limits: **1,000 requests/day, 8,000 tokens/minute**):
  - `1 replica, 1 user`: 6 requests, `0.06` RPS, `15,342 ms` avg latency, `21,936 ms` P95, `0%` errors.
  - `1 replica, 2 users`: 13 requests, `0.13` RPS, `14,655 ms` avg latency, `39,000 ms` P95, `30.77%` errors (34 HTTP 429s from Groq retried and gracefully degraded to 503 after retry budget exhausted).
- **Primary Infrastructure Bottleneck:** CPU-bound `BAAI/bge-small-en-v1.5` inference in `embedding` (~1 CPU core / ~650 MB per replica); beyond 2 replicas on a single 8-vCPU host, CPU contention flattens scaling. Under real LLM calls, Groq's 8K TPM quota is the overriding bottleneck (~3–4 queries/min at `top_k=5`).

---

## 8. Reliability & Fault-Tolerance Testing (Section 9)

All 7 required failure scenarios were tested and verified (`fault_tests/m1_results.txt` & `fault_tests/m2_results.txt`):

| # | Failure Scenario | Owner | Observed System Behavior | Status |
|---|---|---|---|---|
| 1 | Embedding replica fails | M1 | Scaled to 2 replicas and killed one (`docker kill`); Nginx passive health checks routed 3/3 live `/query` requests to surviving replica with HTTP 200 | PASS |
| 2 | Qdrant node fails | M1 | Stopped `qdrant-node-2`; search on `qdrant-node-1` (`replication_factor=2`, `consistency=1`) continued returning HTTP 200 hits | PASS |
| 3 | LLM API unavailable | M2 | Unreachable `LLM_BASE_URL` -> 3 bounded attempts (12.6s) + graceful HTTP 503 (`llm_timeout`); invalid key -> immediate HTTP 503 (`llm_http_401`, no retry storm, key masked) | PASS |
| 4 | Invalid document uploaded | M1 | Uploaded `data/invalid_test.pdf` -> HTTP 400 JSON error, structured JSON error logged, `/health` remained HTTP 200 | PASS |
| 5 | Duplicate document uploaded | M1 | Re-uploaded `Domestic-Air-Travel-Policy.pdf` -> `chunks_indexed=0`, `skipped_duplicates=25`, Qdrant count unchanged | PASS |
| 6 | High concurrent load | M2 | 200 Locust users for 180s -> ~43 RPS evenly split across 2 gateway replicas; excess load shed via fast 503 + `Retry-After`; 0 crashes/OOMs; `HighQueryLatency` & `HighErrorRate` alerts fired | PASS |
| 7 | Relevant context unavailable | M2 | Bitcoin price (`score 0.52 < 0.60`) abstained at retrieval (0 LLM tokens); Spacecraft damage abstained by grounded LLM prompt (`abstained: true`, no citations) | PASS |

---

## 9. Limitations & Future Improvements
1. **Single-Host CPU Contention:** Running all containers and load generators on one laptop causes CPU saturation past 2 embedding replicas. Multi-node Kubernetes with Horizontal Pod Autoscaling (HPA) or ONNX/GPU embedding serving would restore linear scaling.
2. **External LLM Free-Tier Throttling:** Groq's `8,000 TPM` limit restricts uncached real-LLM throughput to ~3–4 queries/minute. Adding **Redis semantic/response caching** and **hybrid BM25 + cross-encoder reranking** (fewer, higher-precision chunks sent to LLM) would substantially lower token usage, cost, and latency.
3. **Scanned PDF OCR Latency:** Tesseract OCR takes ~20–75s per scanned policy; moving ingestion onto an async **RabbitMQ/Kafka** worker queue would further decouple batch uploads.
