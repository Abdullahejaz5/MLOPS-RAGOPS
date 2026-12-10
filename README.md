# Scalable RAG System with RAGOps — Insurance Policy QA

Production-oriented Retrieval-Augmented Generation (RAG) system built with independent offline ingestion and online query pipelines, distributed Qdrant vector storage, horizontal service scaling behind Nginx, full Prometheus/Grafana/Loki observability, automated Ragas quality evaluation, and Locust load benchmarking.

---

## Architecture

![System Architecture](docs/images/architecture_diagram.png)

- **Offline Pipeline (`services/ingestion/`, `services/embedding/`):** Parses UBL Insurers policy PDFs (with automatic `tesseract-ocr` fallback for scanned PDFs), normalizes text identically to query preprocessing, splits into token chunks (`cl100k_base`), deduplicates via SHA-256 + deterministic UUIDv5 point IDs, embeds via `BAAI/bge-small-en-v1.5`, and indexes into a 2-node distributed Qdrant cluster (`shard_number=2`, `replication_factor=2`). Isolated CPU/RAM budget (`1 CPU / 1 GB`) keeps online query latency unaffected during ingestion.
- **Online Pipeline (`services/gateway/`, `services/retrieval/`, `services/generation/`):** Nginx (`:8000`) load-balances across stateless replicas using dynamic Docker DNS resolution (`resolver 127.0.0.11 valid=5s`) and passive health checks. Gateway assigns/propagates `X-Request-ID`, enforces concurrency backpressure (`MAX_CONCURRENT_REQUESTS=32`), calls Retrieval (Qdrant node failover + calibrated similarity threshold `0.60`), and calls Generation (`openai/gpt-oss-20b` via Groq API with grounded citations, two-layer abstention, bounded retries, token/cost tracking, and `MOCK_LLM` load-test mode).
- **Observability Stack (`infra/`):** Prometheus scrapes all service replicas, Qdrant nodes, cAdvisor, and a Docker Engine stats exporter; Alertmanager routes 4 alert rules (`HighQueryLatency`, `HighErrorRate`, `ServiceUnavailable`, `ServiceAbsent`); Promtail ships structured JSON logs to Loki; Grafana auto-provisions dashboards covering all 10 required metrics.

---

## Prerequisites & Quick Start

### Prerequisites
- Docker & Docker Compose v2
- Python 3.11+ (only needed for running host evaluation/load scripts)
- A Groq API key (`GROQ_API_KEY` from https://console.groq.com/)

### Single-Command Deployment
```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...

docker compose up --build -d
```
On startup, `qdrant-init` creates the distributed `insurance_policies` collection (`shards=2, replication=2`) and `data-loader` idempotently ingests all 5 UBL policy PDFs (`97` chunks at default `512/51`).

### Horizontal Scaling
```bash
docker compose up -d --scale gateway=4 --scale retrieval=4 --scale generation=4 --scale embedding=4
```

### Live Service & Monitoring URLs
| Service | URL | Notes |
|---|---|---|
| Public API Gateway (Nginx LB) | `http://localhost:8000` | `POST /query`, `POST /ingest`, `GET /health`, `GET /metrics` |
| Grafana Dashboards | `http://localhost:3000` | Login `admin` / `admin` (anonymous viewer enabled); dashboard **RAGOps - Insurance Policy QA** |
| Prometheus | `http://localhost:9090` | Targets & alert rules |
| Alertmanager | `http://localhost:9093` | Active alert notifications |
| Loki API | `http://localhost:3100` | Structured JSON logs (`request_id`, `service`, `level`) |
| Ingestion Service | `http://localhost:8005` | Direct offline ingestion endpoint (`POST /ingest`) |
| Qdrant Cluster | `http://localhost:6333/dashboard` | Node 1 `:6333`, Node 2 `:6343` |

---

## API Documentation

### 1. Query the RAG System — `POST /query`
```bash
curl -s http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the maximum reimbursement for a lost passport abroad?", "top_k": 5}'
```
Response (`common.schemas.QueryResponse`):
```json
{
  "request_id": "439594a5-643a-47b6-837d-1627572df11a",
  "answer": "The maximum reimbursement for a lost passport abroad is USD 300.",
  "abstained": false,
  "citations": [
    {
      "document_id": "Policy-Wording-ScheduleEx..pdf",
      "page": 6,
      "section": "EXCLUSIONS APPLICABLE TO LOSS OF BAGGAGE CHECKED-IN:"
    }
  ],
  "retrieved_contexts": ["..."],
  "timings_ms": {
    "retrieval": 45.2,
    "generation": 612.8,
    "total": 660.1,
    "input_tokens": 1925,
    "output_tokens": 51,
    "estimated_cost_usd": 0.00015967
  }
}
```

### 2. Ingest a Policy PDF — `POST /ingest`
Supports optional `chunk_size` (64–2048) and `chunk_overlap` (0–512) query parameters:
```bash
curl -s -F "file=@data/policies/Domestic-Air-Travel-Policy.pdf" \
  "http://localhost:8000/ingest?chunk_size=512&chunk_overlap=51"
```
Response (`common.schemas.IngestResponse`):
```json
{
  "document_id": "Domestic-Air-Travel-Policy.pdf",
  "chunks_indexed": 25,
  "skipped_duplicates": 0,
  "status": "indexed",
  "latency_ms": 2404.86,
  "error": null
}
```

### 3. Internal Service Endpoints
- **Embedding (`:8001`):** `POST /embed` (`{"texts": [...]}`) -> 384-dim normalized vectors (`BAAI/bge-small-en-v1.5`)
- **Retrieval (`:8002`):** `POST /retrieve` (`{"query": "...", "top_k": 5}`) -> ranked chunks + `sufficient_context`
- **Generation (`:8003`):** `POST /generate` (`{"query": "...", "chunks": [...], "sufficient_context": true}`) -> cited answer / abstention + token & cost metrics
- **Health & Metrics:** `GET /health` and `GET /metrics` on every service.

---

## Dataset & 50-Question Evaluation Set

Frozen dataset snapshot in `data/policies/` (UBL Insurers Policy Wordings):
- `Domestic-Air-Travel-Policy.pdf` (text, 25 chunks)
- `Home-Insurance-Policy.pdf` (scanned -> OCR, 20 chunks)
- `Motor-Insurance-Policy.pdf` (scanned -> OCR, 9 chunks)
- `Personal-Accident-Insurance-Policy.pdf` (scanned -> OCR, 6 chunks)
- `Policy-Wording-ScheduleEx..pdf` (International Travel text, 37 chunks)

Manually verified 50-question golden evaluation set with ground-truth answers and `(document_id, page, section)` references:
- [evaluation/questions_m1.json](evaluation/questions_m1.json) (25 questions: `m1_01`–`m1_25`)
- [evaluation/questions_m2.json](evaluation/questions_m2.json) (25 questions: `m2_01`–`m2_25`)
- Combined category distribution: **15** `simple_factual`, **10** `complex_conditional`, **10** `cross_document`, **5** `exclusions_limitations`, **5** `unanswerable`, **5** `irrelevant`.

---

## Running Evaluation, Load Tests & Fault-Tolerance Tests

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
pip install -r evaluation/requirements.txt -r load_tests/requirements.txt

# Validate evaluation questions
python evaluation/validate_questions.py
python evaluation/validate_questions_m2.py

# Run Ragas evaluation & parameter experiments (Chunk Size, Overlap, Top-K)
python evaluation/run_experiments.py
python evaluation/plot_experiments.py

# Run 1/2/4 replica load test matrix (MOCK_LLM=true) & generate plots
python load_tests/run_load_matrix.py --mode mock
python load_tests/plot_load_results.py

# Run fault-tolerance tests
python fault_tests/run_m1_fault_tests.py
python fault_tests/run_m2_fault_tests.py
```

---

## Reports & Team Ownership
- **Technical Report (Full System, Member 1 + Member 2 Synthesis):** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **Member 2 Infrastructure, Scaling & Observability Details:** [docs/MEMBER2_REPORT.md](docs/MEMBER2_REPORT.md)
- **Member 1 Track:** `common/`, distributed Qdrant cluster, `embedding`, `ingestion` (OCR + dedup), `questions_m1.json`, Ragas experiments (`evaluation/`), Fault Tests #1, #2, #4, #5.
- **Member 2 Track:** `retrieval`, `generation`, `gateway`, `nginx`, Prometheus/Grafana/Loki/Alertmanager stack, master `docker-compose.yml`, `questions_m2.json`, Locust 1/2/4 replica benchmarks (`load_tests/`), Fault Tests #3, #6, #7.
