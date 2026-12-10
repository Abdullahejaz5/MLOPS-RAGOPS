# Technical Report - Member 2 Contribution

**Scope:** online query pipeline (Retrieval, Generation, API Gateway), Nginx load balancing,
monitoring/logging/alerting, master Docker Compose deployment, 25 evaluation questions,
Section 8 load testing & scalability evaluation, and fault-tolerance tests #3, #6, #7.

---

## 1. System Architecture

![System architecture](images/architecture_diagram.png)

*Figure 1 - System architecture (editable vector source: `docs/images/architecture_diagram.svg`).*

**Query flow.** The client calls Nginx (`:8000`), which load-balances across gateway replicas.
The gateway assigns an `X-Request-ID` and calls Retrieval, which embeds the query through the
embedding load balancer and searches the 2-node Qdrant cluster. The gateway then sends the
retrieved chunks to Generation, which calls Groq with a grounded prompt, and returns the answer,
citations, retrieved contexts and per-stage timings. The same request ID is carried through every
service, so a single request can be traced end-to-end in Loki.

---

## 2. Online Pipeline Design

### 2.1 Retrieval Service (port 8002)
- Calls the Embedding service with a **10 s timeout and 2 bounded retries** (exponential backoff).
- Searches Qdrant via REST, alternating the starting node and **failing over** to the other node
  if one is unreachable. Read consistency `1` allows queries to succeed with one node down.
- **Abstention threshold:** if no chunk scores at least `SIMILARITY_THRESHOLD`, it returns
  `sufficient_context = false` and no chunks.
- **Threshold calibration:** we measured top-1 cosine scores for all 50 evaluation questions.
  bge-small gives high similarity even to unrelated text, so the suggested 0.45 let 12 of 15
  should-abstain questions through. **0.60** kept all 40 answerable questions (lowest score 0.638)
  and blocked all irrelevant ones.

| Threshold | Answerable kept | Should-abstain blocked | Accuracy |
|---|---|---|---|
| 0.45 | 40/40 | 3/15 | 78.2 % |
| 0.55 | 40/40 | 7/15 | 85.5 % |
| **0.60 (chosen)** | **40/40** | **9/15** | **89.1 %** |
| 0.65 | 39/40 | 9/15 | 87.3 % |
| 0.70 | 38/40 | 12/15 | 90.9 % |

  Questions that are close to the domain but unanswerable (e.g. "spacecraft damage",
  "premium for a 1300cc car") score as high as real questions (0.68-0.74). These are handled by a
  **second abstention layer** in the LLM prompt. The two layers together mean off-topic questions
  cost zero LLM tokens, while in-domain unanswerable ones are still refused.

### 2.2 Generation Service (port 8003)
- **Abstains without calling the LLM** when retrieval found no sufficient context.
- Calls **Groq `openai/gpt-oss-20b`** (temperature 0, JSON mode, low reasoning effort). The
  system prompt only allows answers from the numbered policy excerpts, requires inline
  `[document_id, page, section]` citations, and forces abstention when the answer is not present.
  The model returns the excerpt numbers it used, and the service turns these into exact
  citations from chunk metadata, so citations can't be hallucinated.
- **Resilience:** 15 s timeout and at most 2 retries with exponential backoff (honouring Groq's
  `Retry-After`) for timeouts, connection errors, 429 and 5xx. 401/400 errors are not retried.
  After the retries run out it logs a structured error, increments `rag_errors_total` and
  returns **HTTP 503 + Retry-After** instead of crashing. API keys are masked in all logs.
- **MOCK_LLM mode:** about 150 ms of simulated latency with a deterministic grounded answer, used
  only for infrastructure load testing so Groq rate limits don't distort the results.
- **Cost tracking:** token counts from Groq's `usage` field, priced at $0.075 / $0.30 per 1M
  input/output tokens. A typical answer costs about **$0.00016** (≈1,850 input + 60 output tokens).

### 2.3 API Gateway (port 8000)
- Single entry point: `POST /query`, `POST /ingest` (multipart proxy to Ingestion), `/health`, `/metrics`.
- Returns `QueryResponse` including `retrieved_contexts` (needed by Ragas) and `timings_ms`
  (retrieval, generation, total, tokens, cost).
- **Backpressure:** each replica allows `MAX_CONCURRENT_REQUESTS = 32` in-flight queries. A
  request waits at most 2 s for a slot, otherwise it gets an immediate **503 + Retry-After**. Under
  overload the system rejects excess requests quickly instead of queueing without limit and
  running out of memory. We chose 503 rather than 429 so overload shows up in the 5xx error-rate alert.

---

## 3. Infrastructure & Deployment

- **Nginx** load-balances gateway, retrieval, generation and embedding replicas. It uses Docker's
  internal DNS (`resolver 127.0.0.11 valid=5s` + `resolve`), so replicas added with
  `docker compose --scale` are discovered within 5 seconds without a restart. **Passive health checks**
  (`max_fails=2 fail_timeout=5s`) and `proxy_next_upstream` route traffic away from a dead replica.
- **Single-command deployment:** `docker compose up --build -d` starts 17 containers. A
  `qdrant-init` one-shot creates the sharded/replicated collection and a `data-loader` one-shot
  indexes the 5 policy PDFs (97 chunks; re-runs are skipped by de-duplication).
- **Scalable services publish no host ports**, so
  `docker compose up -d --scale gateway=4 --scale retrieval=4 --scale generation=4 --scale embedding=4` works.
- **Resource isolation:** online services are limited to 0.5 CPU / 256 MB, embedding to 1 CPU / 1 GB,
  and the **offline ingestion service runs in its own 1 CPU / 1 GB budget** so OCR and chunking can't
  slow down online queries.

---

## 4. Monitoring, Logging & Alerting

- **Prometheus** scrapes every replica individually (DNS service discovery) plus Ingestion, both
  Qdrant nodes and container resource metrics, every 5 s.
- **Grafana dashboard** (auto-provisioned) covers all 10 required metrics: throughput (RPS),
  end-to-end latency, P50/P95/P99, embedding/retrieval/LLM stage latency, error rate %, CPU and
  memory per service, input/output tokens, ingestion chunks/sec, Qdrant vector count/query
  latency/storage, and estimated LLM cost. It also shows replica counts, backpressure
  (in-flight vs capacity), alert status, and a Loki log explorer filterable by service, level and request ID.
- **Loki + Promtail** collect every container's structured JSON logs. `service` and `level` become
  labels; `request_id` and `latency_ms` are stored as structured metadata, so a single request can be
  traced across gateway, retrieval, embedding and generation.
- **Alerts** (Prometheus -> Alertmanager -> Grafana):

| Alert | Condition |
|---|---|
| HighQueryLatency | Gateway P95 latency > 3 s for 1 min |
| HighErrorRate | Gateway 5xx ratio > 5 % over 2 min (for 30 s) |
| ServiceUnavailable | Any RAG service / Qdrant target `up == 0` for 30 s |
| ServiceAbsent (extra) | A scalable service has no healthy replica |

- **Challenge:** on Docker Desktop with the containerd image store, cAdvisor can't read
  per-container stats. We kept cAdvisor and added a small exporter that reads the Docker Engine API
  and publishes the same metric names, so CPU/memory panels work on any host.

---

## 5. Evaluation Dataset Contribution

25 new questions (`evaluation/questions_m2.json`, ids `m2_01`-`m2_25`), each ground truth checked
against the indexed policy text, with `(document_id, page, section)` sources:

| Category | Count | Examples |
|---|---|---|
| simple_factual | 7 | lost passport limit (USD 300), credit-card cash advance (USD 1,000, repay in 45 days), CNIC snatch (PKR 1,000) |
| complex_conditional | 5 | domestic flight delay (2 h) conditions, international delayed departure (8 h, USD 500), motor market-value clause |
| cross_document | 5 | baggage cover domestic vs international, arbitration rules across 3 policies, "accident" definitions |
| exclusions_limitations | 3 | dangerous sports, baggage exclusions, excluded countries & COVID-19 restrictions |
| unanswerable | 2 | motor premium for a 1300cc car, multi-policy discount |
| irrelevant | 3 | boiling point of water, Pride and Prejudice, Python code |

Together with Member 1's 25 questions, this forms the **50-question evaluation set**.

---

## 6. Load Testing & Scalability (Section 8)

**Method.** Locust sends realistic policy questions (90 %) and out-of-scope questions (10 %) to
`POST /query`. Each of the 15 cells (1/2/4 replicas × 1/10/25/50/100 users) runs for 60 s while
CPU/memory per service are sampled. The full matrix uses `MOCK_LLM=true` so it measures
infrastructure scaling only. A separate small real-Groq run is reported on its own, and the two
are never mixed.

### 6.1 Infrastructure scaling (MOCK_LLM = true)

| Replicas | Users | Throughput (RPS) | Avg latency (ms) | P95 (ms) | Error % | CPU (% core) | Memory (MiB) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.84 | 215 | 260 | 0.0 | 8 | 758 |
| 1 | 10 | 7.38 | 292 | 620 | 0.0 | 62 | 765 |
| 1 | 25 | 7.32 | 2,314 | 3,000 | 0.0 | 117 | 781 |
| 1 | 50 | 7.92 | 5,016 | 6,700 | 4.2 | 123 | 814 |
| 1 | 100 | 21.15* | 3,416 | 6,400 | 62.0 | 134 | 840 |
| 2 | 1 | 0.81 | 208 | 270 | 0.0 | 26 | 1,571 |
| 2 | 10 | 7.79 | 261 | 420 | 0.0 | 69 | 1,578 |
| 2 | 25 | 15.63 | 565 | 1,200 | 0.0 | 233 | 1,586 |
| 2 | 50 | 16.06 | 2,007 | 2,800 | 0.0 | 241 | 1,605 |
| 2 | 100 | 16.21 | 4,887 | 6,300 | 4.1 | 252 | 1,620 |
| 4 | 1 | 0.81 | 227 | 300 | 0.0 | 19 | 2,660 |
| 4 | 10 | 7.53 | 270 | 450 | 0.0 | 88 | 2,655 |
| 4 | 25 | 17.18 | 396 | 840 | 0.0 | 298 | 2,648 |
| 4 | 50 | 15.98 | 2,013 | 5,300 | 0.0 | 453 | 2,657 |
| 4 | 100 | 23.52 | 3,093 | 4,600 | 0.0 | 486 | 2,682 |

\*Includes fast 503 rejections from gateway backpressure.

![Scalability](../load_tests/results/scalability_mock.png)

*Figure 2 - Throughput, latency, error rate, CPU and memory vs. concurrent users for 1/2/4 replicas (MOCK_LLM).*

![Resources by service](../load_tests/results/resources_by_service_mock.png)

*Figure 3 - CPU and memory per service at each load level; the embedding service dominates CPU.*

**Analysis.**
1. **One replica saturates at ~7.5 RPS.** Beyond 10 users, latency climbs (P95 3 s at 25 users).
   At 100 users the gateway sheds 62 % of requests with fast 503s. The system degrades gracefully
   instead of crashing.
2. **Two replicas double saturation throughput (~16 RPS)** with zero errors up to 50 users.
3. **Four replicas** give the best tail latency (P95 840 ms vs 3,000 ms with one replica at
   25 users) and **0 % errors even at 100 users**, with the highest throughput (23.5 RPS).
4. **The bottleneck is the embedding service.** CPU-bound transformer inference uses about 1 core per
   replica, while gateway, retrieval and generation use under 0.3 core each. Gains from 2 to 4
   replicas flatten because all containers *and* the load generator share one 8-vCPU host.
   On separate nodes, throughput would keep scaling with replicas.
5. **Memory scales linearly** with replicas (~650 MB per embedding replica, < 60 MB for the others).

### 6.2 Real Groq end-to-end run

| Replicas | Users | Requests (90 s) | RPS | Avg latency (ms) | P95 (ms) | Error % |
|---|---|---|---|---|---|---|
| 1 | 1 | 6 | 0.06 | 15,342 | 21,936 | 0.0 |
| 1 | 2 | 13 | 0.13 | 14,655 | 39,000 | 30.8 |

The account's Groq limits for `gpt-oss-20b` are **1,000 requests/day and 8,000 tokens/minute**.
Each RAG query uses about 1.8-2.5K input tokens, so only about 3-4 queries per minute are possible.
During this run Groq returned **34 HTTP 429** responses. The generation service retried them
(honouring `Retry-After`), which caused the 15-39 s latencies, and returned graceful 503s once
retries ran out. Without throttling, a real query takes **under 1 s end-to-end** (~0.8 s LLM).
Real-LLM throughput is therefore limited by the provider quota, not by our infrastructure.

---

## 7. Fault-Tolerance Tests (Member 2: #3, #6, #7)

| # | Scenario | Expected | Observed | Result |
|---|---|---|---|---|
| 3a | LLM base URL unreachable | bounded retries, graceful 503 | HTTP 503 (`llm_timeout`) after 12.6 s; Loki shows exactly 3 attempts (1 + 2 retries) for the request ID; all services stay healthy | PASS |
| 3b | Invalid Groq API key | no retry storm, graceful 503 | HTTP 503 (`llm_http_401`) in 0.75 s, 1 attempt (401 not retryable); key never logged | PASS |
| 6 | 200 concurrent users for 3 min, 2 replicas | load balancing, backpressure, no crashes, alerts | 7,746 requests at 43 RPS; Nginx split traffic 3,926 / 3,957 across gateway replicas; 5,307 fast 503s from backpressure; **0 crashes / restarts / OOM kills**; `HighQueryLatency` fired at ~40 s and `HighErrorRate` at ~50 s (Prometheus + Alertmanager) . **Reproduced** in a second run (used for the screenshots): 7,355 requests at 41 RPS, split 3,712 / 3,770, no crashes, both alerts fired | PASS |
| 7a | "What is the price of Bitcoin today?" | abstain, no hallucination | `abstained: true`, no citations; top score 0.52 < 0.60, so **the LLM was never called** (0 tokens) | PASS |
| 7b | "Does travel insurance cover damage to a spacecraft?" | abstain, no hallucination | `abstained: true`, no citations; passed the threshold but the **grounded Groq prompt refused** it | PASS |

Evidence: `fault_tests/m2_results.txt` and `fault_tests/evidence/` (Loki logs per request ID,
Locust CSVs, Alertmanager JSON).

---

## 8. Key Design Decisions & Challenges

| Decision / challenge | Rationale |
|---|---|
| Two-layer abstention (similarity threshold + LLM prompt) | Off-topic queries cost zero tokens; in-domain unanswerable queries are still refused |
| Threshold calibrated to 0.60 instead of 0.45 | bge-small gives high similarity to unrelated text; 0.45 missed 80 % of should-abstain questions |
| Citations built from returned excerpt numbers | Citations always match real chunk metadata, so they can't be hallucinated |
| Gateway rejects with 503 + Retry-After | Fast failure under overload keeps latency bounded and makes overload visible in alerts |
| Nginx DNS re-resolution | Scaling needs no config change or restart |
| MOCK_LLM for scaling, separate real run | Groq's 8K TPM quota would otherwise dominate every measurement |
| Docker-stats exporter alongside cAdvisor | cAdvisor can't read container stats with Docker's containerd image store |

## 9. Limitations & Future Work
- All replicas share one host, so scaling beyond 2 replicas is CPU-bound. A multi-node deployment
  (Docker Swarm / Kubernetes) would show near-linear scaling.
- Real-LLM throughput is capped by the Groq free tier; a paid tier, response caching for repeated
  questions, or a smaller top-k would raise it.
- Embedding inference on CPU dominates latency; ONNX/quantised models or GPU inference would
  raise capacity per replica.

---

## 10. Evidence Screenshots

All screenshots were captured from the running stack (`docker compose up --build -d`) while
fault test #6 drove 200 concurrent users against 2 replicas of every stateless service.

![Grafana overview](screenshots/grafana_1_overview_throughput_latency.png)

*Figure 4 - Grafana: overview stats (43.7 RPS, P95, 5xx rate, 97 vectors, 2 firing alerts, 2 replicas per service), metrics 1-3 (throughput by status, average latency, P50/P95/P99).*

![Grafana stage latency, errors, CPU, memory](screenshots/grafana_2_stage_latency_errors_cpu_memory.png)

*Figure 5 - Grafana: metric 4 (stage latency), 5 (error rate and errors by type), 6 (CPU and memory per service).*

![Grafana tokens, cost, ingestion, Qdrant](screenshots/grafana_3_tokens_cost_ingestion_qdrant.png)

*Figure 6 - Grafana: metric 7 (tokens), 10 (LLM cost), 8 (ingestion throughput), 9 (Qdrant vector count, query latency, storage) and gateway backpressure (in-flight capped at 2 x 32).*

![Grafana alerts and logs](screenshots/grafana_4_alerts_logs.png)

*Figure 7 - Grafana: HighQueryLatency and HighErrorRate firing, alert rules, the Loki logs explorer (backpressure WARNINGs, nginx upstream logs) and error-log volume per service.*

![Loki trace by request id](screenshots/grafana_5_loki_trace_by_request_id.png)

*Figure 8 - One request traced across nginx, embedding, retrieval, generation and gateway by `X-Request-ID` (fault test #3a: 3 LLM attempts, then a graceful 503).*

![Prometheus alerts](screenshots/prometheus_alerts.png)

*Figure 9 - Prometheus: both alerts firing during the high-load test.*

![Alertmanager](screenshots/alertmanager.png)

*Figure 10 - Alertmanager received both alerts.*

![Prometheus targets](screenshots/prometheus_targets.png)

*Figure 11 - Prometheus targets: every replica discovered individually via DNS service discovery; all UP.*

![Fault tests 3 and 7](screenshots/fault_tests_3_7_terminal.png)

*Figure 12 - Fault tests #3 (LLM unavailable: bounded retries, graceful 503, services stay healthy) and #7 (abstention, no hallucination).*
