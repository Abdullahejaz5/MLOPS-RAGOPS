# Member 2 - Online RAG Pipeline, Infrastructure, Monitoring & Scalability

This document covers everything Member 2 built on top of Member 1's foundation
(`common/`, Qdrant cluster, Embedding and Ingestion services, data snapshot,
`questions_m1.json`). Member 1's files were not modified, apart from appending
Member 2 settings to `.env.example`.

## 1. Quick start

```bash
cp .env.example .env              # paste GROQ_API_KEY
docker compose up --build -d      # single command: builds, creates the Qdrant
                                  # collection and indexes all 5 policy PDFs
curl -s localhost:8000/query -H 'Content-Type: application/json' \
     -d '{"query":"What is the maximum reimbursement for a lost passport abroad?","top_k":5}'

# horizontal scaling behind Nginx (no host-port collisions)
docker compose up -d --scale gateway=4 --scale retrieval=4 --scale generation=4 --scale embedding=4
```

| URL | What |
|---|---|
| http://localhost:8000 | Public API (Nginx -> gateway replicas): `POST /query`, `POST /ingest`, `GET /health`, `GET /metrics` |
| http://localhost:3000 | Grafana (admin/admin, anonymous viewer on) - dashboard **RAGOps - Insurance Policy QA** |
| http://localhost:9090 | Prometheus (targets, alert rules) |
| http://localhost:9093 | Alertmanager |
| http://localhost:3100 | Loki API |
| :8001 / :8002 / :8003 | Nginx internal load balancers for embedding / retrieval / generation (exposed for tests) |
| :8005, :6333, :6343 | Member 1's ingestion and Qdrant nodes (unchanged) |

`data-loader` is a one-shot container that uploads `data/policies/*.pdf` to the
ingestion service on every start; chunk de-duplication makes it idempotent
(first run: 97 chunks indexed, later runs: all skipped as duplicates).

## 2. Architecture (request path)

```
client ──► Nginx :80 (least_conn, passive health checks, Docker DNS re-resolve)
             │
             ▼
        gateway xN ──(X-Request-ID)──► Nginx :8002 ──► retrieval xN ──► Nginx :8001 ──► embedding xN
             │                                          │
             │                                          └──► Qdrant node-1 / node-2 (failover, read consistency 1)
             └──(X-Request-ID)──► Nginx :8003 ──► generation xN ──► Groq API (or MOCK_LLM)

all services ──stdout JSON──► Promtail ──► Loki ──► Grafana
all /metrics + Qdrant + cAdvisor/docker-stats ──► Prometheus ──► Alertmanager / Grafana
```

## 3. Services built (Tasks 1-3)

### Retrieval (`services/retrieval/`, port 8002)
* Embeds the query via the embedding LB with a 10 s timeout and 2 bounded retries (exponential backoff).
* Searches Qdrant over REST, round-robin start node, automatic failover to the other node,
  `consistency=1` so reads succeed with one node down.
* **Abstention threshold** `SIMILARITY_THRESHOLD=0.60`: if there are no hits or the top
  cosine score is below it, returns `sufficient_context=false` and no chunks.
* Metrics: `qdrant_query_latency_seconds`, `qdrant_vectors_total` (refreshed every 15 s),
  `stage_latency_seconds{service="retrieval"}`, `rag_requests_total`, `rag_errors_total`.
  Logs `retrieved_doc_ids` as `doc#pN`.

**Threshold calibration** (`evaluation/calibrate_threshold.py`, all 50 questions plus 5 extra off-topic ones):
bge-small-en-v1.5 cosine scores are high even for unrelated text, so the
handoff's example 0.45 lets 12/15 should-abstain questions through. 0.60 keeps
**40/40 answerable** questions (lowest 0.638) and blocks **all irrelevant**
questions (Bitcoin, FIFA, boiling point, code, ...). Near-domain unanswerable
questions ("spacecraft", "submarine", premium amounts) score 0.68-0.74, the same as
real questions, so the generation prompt handles them. That gives two layers:
retrieval rejects off-topic questions without spending tokens, and the LLM
rejects in-domain questions the documents can't answer.

### Generation (`services/generation/`, port 8003)
* Abstains immediately (no LLM call) when `sufficient_context=false` or no chunks.
* `MOCK_LLM=true`: ~150 ms simulated latency, deterministic grounded answer built from the
  top chunk, citations and estimated token counts (used only for infrastructure load tests).
* Real mode: Groq OpenAI-compatible `chat/completions` with `openai/gpt-oss-20b`,
  `temperature=0`, JSON mode, `reasoning_effort=low`. The system prompt only allows
  answers from the numbered excerpts with inline `[document_id, page, section]` citations,
  and requires abstention when the excerpts don't contain the answer.
  The model returns the excerpt numbers it used, and the service turns those into exact
  citations from chunk metadata.
* Timeout 15 s, max 2 retries on timeouts/connection errors/408/409/429/5xx with
  exponential backoff (honours `Retry-After`, capped at 20 s); 401/403/400 are not retried.
  Persistent failure -> `RAG_ERRORS_TOTAL` + structured error log + graceful **HTTP 503**
  JSON with `Retry-After`. The API key is never logged (masked by `common.logger`).
* Metrics: `rag_tokens_total{type}`, `rag_llm_cost_usd_total` (Groq list price
  $0.075 / $0.30 per 1M input/output tokens, configurable), `llm_call_latency_seconds{outcome}`,
  `stage_latency_seconds{service="generation"}`.

### API Gateway (`services/gateway/`, port 8000)
* Generates/propagates `X-Request-ID` (also returned as a response header) to retrieval,
  generation, and from retrieval to embedding.
* `POST /query` returns `common.schemas.QueryResponse` with `retrieved_contexts` (chunk texts,
  needed by Ragas) and `timings_ms` (`retrieval`, `generation`, `total` + service-side
  timings, tokens and cost).
* `POST /ingest` proxies multipart PDF uploads (optional `chunk_size`/`chunk_overlap`) to ingestion.
* **Backpressure**: `asyncio.Semaphore(MAX_CONCURRENT_REQUESTS=32)` per replica; a request
  waits at most `QUEUE_TIMEOUT_S=2` for a slot, otherwise gets **503 + Retry-After**
  (configurable to 429 via `OVERLOAD_STATUS_CODE`). 503 was chosen so overload is visible
  in the 5xx `HighErrorRate` alert. Gauges `gateway_inflight_requests` /
  `gateway_max_concurrent_requests`.

### Nginx (`infra/nginx/nginx.conf`)
* `resolver 127.0.0.11 valid=5s` + `server <svc>:<port> resolve` (open-source Nginx >= 1.27.3)
  so every replica created by `--scale` is discovered within seconds without a reload.
* `least_conn`, keep-alive upstream pools, passive health checks `max_fails=2 fail_timeout=5s`,
  `proxy_next_upstream error ...` to route around a killed replica. Gateway retries happen
  only on connection-level errors so a query is never executed twice.
* JSON access logs (request_id, upstream address, status, timings) shipped to Loki.

## 4. Monitoring, logging & alerts (Task 4)

* **Prometheus** (`infra/prometheus/prometheus.yml`): DNS service discovery for the
  scalable services (one target per replica), static targets for ingestion, both Qdrant
  nodes, cAdvisor and the docker-stats exporter; 5 s scrape interval.
* **Alerts** (`infra/prometheus/alert_rules.yml`) -> Alertmanager:
  1. `HighQueryLatency`: gateway P95 > 3 s for 1 m
  2. `HighErrorRate`: gateway 5xx ratio > 5 % over 2 m (for 30 s)
  3. `ServiceUnavailable`: `up == 0` for any RAG service/Qdrant node for 30 s
  4. (extra) `ServiceAbsent`: a scalable service has no healthy replica at all
* **Loki + Promtail** (`infra/loki/`): Promtail discovers this compose project's containers
  through the Docker socket, parses the JSON logs, and turns `service` and `level` into labels.
  `request_id` and `latency_ms` go into structured metadata, so you can filter by request without
  a high-cardinality index. Example: `{service=~".+"} | request_id="<id>"`.
* **Grafana** (`infra/grafana/`): datasources (Prometheus, Loki, Alertmanager) and the
  dashboard are auto-provisioned. The dashboard is generated by `infra/grafana/build_dashboard.py` and covers
  all 10 required metrics:

| # | Metric | Panel / query source |
|---|---|---|
| 1 | Throughput (RPS) | `rag_requests_total{service="gateway",endpoint="/query"}` by status |
| 2 | End-to-end latency | `stage_latency_seconds{service="gateway"}` avg |
| 3 | P50/P95/P99 | `histogram_quantile` over the gateway histogram |
| 4 | Embedding / retrieval / LLM latency | stage histograms + `qdrant_query_latency_seconds` + `llm_call_latency_seconds` |
| 5 | Error rate % | gateway 5xx ratio + `rag_errors_total` by service/error_type |
| 6 | CPU & memory per service | `container_cpu_usage_seconds_total`, `container_memory_working_set_bytes` by compose service |
| 7 | Input/output tokens | `rag_tokens_total{type}` |
| 8 | Ingestion throughput | `rate(ingestion_chunks_total)` by status + failures |
| 9 | Qdrant vectors, latency, storage | `qdrant_vectors_total`, Qdrant `collections_vector_total`, search P50/P95, `docker_volume_size_bytes` of the Qdrant volumes, Qdrant resident memory |
| 10 | Estimated LLM cost | `rag_llm_cost_usd_total` |

Also: replica counts per service, gateway in-flight vs capacity (backpressure), an alert
table (`ALERTS`) plus an alert-list panel, a Loki log explorer with `service` / `level` /
`request_id` / text filters, and error-log volume per service.

**cAdvisor note.** cAdvisor (`ghcr.io/google/cadvisor:v0.53.0`) is included. On Docker Desktop
with the containerd image store (`docker info` -> `driver-type io.containerd.snapshotter.v1`)
it can't resolve per-container metrics ("failed to identify the read-write layer ID",
google/cadvisor#3643). `infra/docker-stats-exporter/` reads the Docker Engine API and exports
the same metric names and compose labels, plus volume sizes. The dashboard takes the `max`
across both sources, so it works on any host and never double-counts.

## 5. Single-command compose (Task 5)

`docker-compose.yml` combines Member 1's services (`qdrant-node-1/2`, `embedding`,
`ingestion`) with a `qdrant-init` one-shot (runs `infra/qdrant/init_qdrant.py`), a
`data-loader` one-shot, and Member 2's services and observability stack.
* Scalable services (`gateway`, `retrieval`, `generation`, `embedding`) publish **no host
  ports**; Nginx is the only entrypoint, so `--scale` works without port collisions.
* `deploy.resources.limits`: online services 0.5 CPU / 256 MB each, embedding 1 CPU / 1 GB,
  **ingestion isolated at 1 CPU / 1 GB**, so offline OCR and chunking can't starve the query path.
* Fixed project name `mlops-ragops` (used by Promtail/cAdvisor label filters).

## 6. Evaluation questions (Task 6)

`evaluation/questions_m2.json`: 25 questions `m2_01`-`m2_25`, same schema as
`questions_m1.json`, with ground truths checked against the indexed policy text:
7 simple_factual, 5 complex_conditional, 5 cross_document, 3 exclusions_limitations,
2 unanswerable, 3 irrelevant. `python evaluation/validate_questions_m2.py` checks counts,
schema, IDs, document names and that none duplicates an M1 question. Combined with
`questions_m1.json` this is the 50-question set loaded by `evaluation/evaluate_ragas.py`.

## 7. Load testing & scalability (Task 7)

* `load_tests/locustfile.py`: 90 % realistic policy questions, 10 % out-of-scope; a response
  is only a success if it is HTTP 200 with the `QueryResponse` fields.
* `load_tests/run_load_matrix.py`: scales the 4 stateless services to N replicas, runs
  headless Locust per load level (60 s, spawn rate users/5), samples `docker stats`
  per service during each cell, and writes `load_tests/results/summary_<mode>.csv`.
* `load_tests/plot_load_results.py`: `scalability_<mode>.png` (throughput, avg & P95
  latency, error rate, CPU, memory vs users for 1/2/4 replicas), `resources_by_service_<mode>.png`
  and a markdown table.

### 7.1 Infrastructure scaling, `MOCK_LLM=true` (15 cells, host: 8 vCPU / 7.7 GB Docker VM)

|   replicas |   users |   requests |   throughput_rps |   avg_latency_ms |   p95_latency_ms |   error_rate_pct |   cpu_pct_online_total |   mem_mib_online_total |
|-----------:|--------:|-----------:|-----------------:|-----------------:|-----------------:|-----------------:|-----------------------:|-----------------------:|
|          1 |       1 |         49 |             0.84 |            214.7 |              260 |             0    |                    7.8 |                  758   |
|          1 |      10 |        439 |             7.38 |            292.4 |              620 |             0    |                   61.5 |                  765.4 |
|          1 |      25 |        444 |             7.32 |           2313.5 |             3000 |             0    |                  116.9 |                  780.8 |
|          1 |      50 |        497 |             7.92 |           5015.6 |             6700 |             4.23 |                  122.8 |                  813.8 |
|          1 |     100 |       1351 |            21.15 |           3416   |             6400 |            62.03 |                  133.9 |                  839.9 |
|          2 |       1 |         47 |             0.81 |            208   |              270 |             0    |                   25.8 |                 1571.2 |
|          2 |      10 |        463 |             7.79 |            260.8 |              420 |             0    |                   68.5 |                 1578   |
|          2 |      25 |        916 |            15.63 |            565.1 |             1200 |             0    |                  233.1 |                 1585.8 |
|          2 |      50 |        970 |            16.06 |           2006.8 |             2800 |             0    |                  240.7 |                 1604.5 |
|          2 |     100 |       1019 |            16.21 |           4887   |             6300 |             4.12 |                  251.6 |                 1619.7 |
|          4 |       1 |         47 |             0.81 |            227.4 |              300 |             0    |                   19.4 |                 2660.2 |
|          4 |      10 |        445 |             7.53 |            269.9 |              450 |             0    |                   88.1 |                 2654.8 |
|          4 |      25 |        998 |            17.18 |            395.9 |              840 |             0    |                  297.6 |                 2647.5 |
|          4 |      50 |        974 |            15.98 |           2012.5 |             5300 |             0    |                  453.3 |                 2657.1 |
|          4 |     100 |       1433 |            23.52 |           3093.2 |             4600 |             0    |                  485.9 |                 2682.4 |

![scalability](../load_tests/results/scalability_mock.png)
![resources](../load_tests/results/resources_by_service_mock.png)

**Findings**
* With 1 replica set, throughput plateaus at ~7.5 RPS; P95 reaches 3 s at 25 users and
  overload starts at 50 users (4 % 503s). At 100 users, 62 % of requests are shed with fast
  503s by the gateway. The service stays up and degrades gracefully instead of timing out.
* 2 replicas double saturation throughput to ~16 RPS: 0 errors up to 50 users, 4 % at 100.
* 4 replicas: lowest latency at 25 users (P95 840 ms vs 3 s with one replica), **0 % errors even at
  100 users**, and the highest throughput (23.5 RPS).
* The bottleneck is the **embedding service** (CPU-bound bge-small inference, about 1 core per
  replica, see the resource chart). Gateway, retrieval and generation use little CPU. Between
  2 and 4 replicas, gains flatten because the 8-vCPU host is shared by 4 embedding replicas,
  Qdrant, the observability stack and the Locust load generator itself. On separate nodes the
  4-replica curve would keep scaling.
* Memory grows linearly with replicas (~650 MB per embedding replica; the other services use under 60 MB each).

### 7.2 Real Groq end-to-end run (kept separate from mock numbers)

|   replicas |   users |   requests |   throughput_rps |   avg_latency_ms |   p95_latency_ms |   error_rate_pct |   cpu_pct_online_total |   mem_mib_online_total |
|-----------:|--------:|-----------:|-----------------:|-----------------:|-----------------:|-----------------:|-----------------------:|-----------------------:|
|          1 |       1 |          6 |             0.06 |          15342.4 |            21936 |             0    |                    7.6 |                  900.2 |
|          1 |       2 |         13 |             0.13 |          14655.4 |            39000 |            30.77 |                    3.4 |                  899.7 |

* 1 user: 6/6 successful real answers, avg latency 15.3 s. 2 users: 13 requests, 4 failed (31 %).
* During these 3 minutes Groq returned **34 HTTP 429** responses. Generation retried them,
  honouring `Retry-After`, which is where the 15-39 s latencies come from. Requests that
  stayed rate-limited after 2 retries became graceful 503s.
* An unthrottled Groq call takes ~0.6-1 s (fault test #7: the spacecraft query answered in ~1 s
  end to end). Real-LLM throughput on this account is limited by the provider's quota, not by
  our infrastructure.

Groq limits for `openai/gpt-oss-20b` on this account, read from the API's
`x-ratelimit-*` headers: **1,000 requests/day, 8,000 tokens/min** (Groq docs list
30 RPM / 8K TPM / 200K TPD for the free tier). One RAG query sends ~1.7-2.5K input tokens
(5 chunks x 512 tokens), so the TPM budget allows only ~3-4 real queries per minute.
That's why the full 15-cell matrix uses `MOCK_LLM=true`, and why the real run uses
1-2 users. Above that, Groq returns 429s, which generation retries (honouring
`Retry-After`) and then turns into 503s.

## 8. Fault-tolerance tests (Task 8)

`python fault_tests/run_m2_fault_tests.py` runs everything and writes
`fault_tests/m2_results.txt` plus per-request Loki logs and Alertmanager JSON in
`fault_tests/evidence/`.

| Test | Setup | Result |
|---|---|---|
| **#3 LLM API unavailable** (a) | `LLM_BASE_URL` set to an unroutable address, timeout 3 s | `POST /query` -> **HTTP 503** with `Retry-After` and `error_type: llm_timeout` after 12.6 s. Loki shows exactly **3 attempts** (1 + 2 retries, `ConnectTimeout`) for the request_id, then the final error log. Gateway and generation `/health` stay 200, and the dummy key never appears in logs. |
| **#3 LLM API unavailable** (b) | Invalid `GROQ_API_KEY` against the real Groq endpoint | **HTTP 503** in 0.75 s, `error_type: llm_http_401`. 401 is not retryable, so there is 1 attempt and no retry storm. Services stay healthy. |
| **#6 High concurrent load** | 200 Locust users for 180 s against 2 replicas of every stateless service, `MOCK_LLM=true` | 7,746 requests at 43 RPS. Nginx split `/query` evenly across the 2 gateway replicas (3,926 / 3,957). The gateway shed overload with **5,307 fast 503 + Retry-After** responses instead of queueing without limit. **No container crashed, restarted or was OOM-killed.** `HighQueryLatency` fired after ~40 s and `HighErrorRate` after ~50 s, both visible in Prometheus, Alertmanager and Grafana. |
| **#7 Relevant context unavailable** | "What is the price of Bitcoin today?" / "Does travel insurance cover damage to a spacecraft?" (real Groq) | Both HTTP 200 with `abstained: true`, the standard abstention answer, no citations and no hallucination. Bitcoin (top score 0.52) is stopped by the retrieval threshold, so the LLM is never called (0 tokens). Spacecraft (score above 0.60) reaches Groq, and the grounded prompt rejects it. |

Grafana screenshots: open the dashboard during `run_m2_fault_tests.py --only 6`.
The "Firing alerts", "Alert status" and "Logs explorer" panels show the alerts and the
structured error logs. Filter by the `request_id` printed in `m2_results.txt`.

## 9. Files added by Member 2

```
docker-compose.yml                    master stack
services/retrieval|generation|gateway/{app.py,Dockerfile,requirements.txt}
infra/nginx/nginx.conf
infra/prometheus/{prometheus.yml,alert_rules.yml}
infra/alertmanager/alertmanager.yml
infra/loki/{loki-config.yml,promtail-config.yml}
infra/grafana/{build_dashboard.py,dashboards/ragops-overview.json,provisioning/...}
infra/docker-stats-exporter/exporter.py
scripts/load_policies.py
evaluation/{questions_m2.json,validate_questions_m2.py,calibrate_threshold.py}
load_tests/{locustfile.py,run_load_matrix.py,plot_load_results.py,requirements.txt,results/}
fault_tests/{run_m2_fault_tests.py,m2_results.txt,evidence/}
```
