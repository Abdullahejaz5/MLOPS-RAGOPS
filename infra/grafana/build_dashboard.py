"""Generates infra/grafana/dashboards/ragops-overview.json.

Run `python infra/grafana/build_dashboard.py` after editing panels. Grafana
auto-loads the JSON through file provisioning.
"""
import json
from pathlib import Path

PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
PROJECT = 'container_label_com_docker_compose_project="mlops-ragops"'
SVC = "container_label_com_docker_compose_service"

panels = []
_next_id = [1]
_y = [0]


def pid():
    _next_id[0] += 1
    return _next_id[0]


def row(title):
    panels.append({"type": "row", "title": title, "id": pid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": _y[0]}, "panels": []})
    _y[0] += 1


def target(expr, legend="", ref="A", instant=False):
    t = {"datasource": PROM, "expr": expr, "legendFormat": legend, "refId": ref}
    if instant:
        t["instant"] = True
        t["range"] = False
    return t


def timeseries(title, targets, x, w, h=8, unit="short", desc="", stack=False):
    panels.append({
        "type": "timeseries", "title": title, "id": pid(), "datasource": PROM, "description": desc,
        "gridPos": {"h": h, "w": w, "x": x, "y": _y[0]},
        "targets": [target(e, l, chr(65 + i)) for i, (e, l) in enumerate(targets)],
        "fieldConfig": {"defaults": {"unit": unit, "custom": {
            "lineWidth": 2, "fillOpacity": 10, "showPoints": "never",
            "stacking": {"mode": "normal" if stack else "none"}}}, "overrides": []},
        "options": {"legend": {"displayMode": "table", "placement": "bottom",
                               "calcs": ["mean", "max", "lastNotNull"]},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
    })


def stat(title, expr, x, w, h=4, unit="short", decimals=None, desc="", thresholds=None):
    defaults = {"unit": unit, "color": {"mode": "thresholds"},
                "thresholds": {"mode": "absolute", "steps": thresholds or [{"color": "green", "value": None}]}}
    if decimals is not None:
        defaults["decimals"] = decimals
    panels.append({
        "type": "stat", "title": title, "id": pid(), "datasource": PROM, "description": desc,
        "gridPos": {"h": h, "w": w, "x": x, "y": _y[0]},
        "targets": [target(expr, "", "A", instant=True)],
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": "value", "graphMode": "none", "textMode": "auto"},
    })


def advance(h):
    _y[0] += h


GW = 'service="gateway"'
QUERY_RATE = f'sum(rate(rag_requests_total{{{GW}, endpoint="/query"}}[1m]))'
ERR_5XX = f'sum(rate(rag_requests_total{{{GW}, endpoint="/query", status=~"5.."}}[1m]))'


def q(quant, svc="gateway"):
    return f'histogram_quantile({quant}, sum by (le) (rate(stage_latency_seconds_bucket{{service="{svc}"}}[1m])))'


# ---------------------------------------------------------------- Overview
row("Overview")
stat("Throughput (RPS)", QUERY_RATE, 0, 4, unit="reqps", decimals=2)
stat("P95 latency", q(0.95), 4, 4, unit="s", decimals=2,
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 2}, {"color": "red", "value": 3}])
stat("Error rate (5xx)", f"100 * ({ERR_5XX} or vector(0)) / clamp_min({QUERY_RATE}, 1e-9)", 8, 4, unit="percent",
     decimals=2, thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 5}])
stat("Qdrant vectors", "max(qdrant_vectors_total)", 12, 4, decimals=0)
stat("Est. LLM cost (USD, total)", "sum(rag_llm_cost_usd_total) or vector(0)", 16, 4, unit="currencyUSD", decimals=5)
stat("Firing alerts", 'count(ALERTS{alertstate="firing"}) or vector(0)', 20, 4, decimals=0,
     thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}])
advance(4)
stat("Gateway replicas up", 'count(up{job="gateway"} == 1) or vector(0)', 0, 4, decimals=0)
stat("Retrieval replicas up", 'count(up{job="retrieval"} == 1) or vector(0)', 4, 4, decimals=0)
stat("Generation replicas up", 'count(up{job="generation"} == 1) or vector(0)', 8, 4, decimals=0)
stat("Embedding replicas up", 'count(up{job="embedding"} == 1) or vector(0)', 12, 4, decimals=0)
stat("Qdrant nodes up", 'count(up{job="qdrant"} == 1) or vector(0)', 16, 4, decimals=0)
stat("Gateway in-flight", "sum(gateway_inflight_requests) or vector(0)", 20, 4, decimals=0)
advance(4)

# ---------------------------------------------------------------- 1-3 Traffic & latency
row("1-3. Throughput & end-to-end latency")
timeseries("1. Request throughput (RPS) by status",
           [(f'sum by (status) (rate(rag_requests_total{{{GW}, endpoint="/query"}}[1m]))', "HTTP {{status}}"),
            (QUERY_RATE, "total")], 0, 8, unit="reqps")
timeseries("2. End-to-end latency (avg)",
           [(f'sum(rate(stage_latency_seconds_sum{{{GW}}}[1m])) / sum(rate(stage_latency_seconds_count{{{GW}}}[1m]))',
             "avg /query latency")], 8, 8, unit="s")
timeseries("3. Latency distribution P50 / P95 / P99",
           [(q(0.50), "P50"), (q(0.95), "P95"), (q(0.99), "P99")], 16, 8, unit="s")
advance(8)

# ---------------------------------------------------------------- 4-5 Stages & errors
row("4-5. Stage latency & errors")
timeseries("4. Stage latency P95 (embedding / retrieval / LLM)",
           [(q(0.95, "embedding"), "embedding P95"),
            (q(0.95, "retrieval"), "retrieval P95 (embed + search)"),
            ('histogram_quantile(0.95, sum by (le) (rate(qdrant_query_latency_seconds_bucket[1m])))', "qdrant search P95"),
            (q(0.95, "generation"), "generation (LLM) P95"),
            ('histogram_quantile(0.95, sum by (le) (rate(llm_call_latency_seconds_bucket{outcome="success"}[1m])))',
             "Groq API call P95")], 0, 12, unit="s")
timeseries("5. Error rate (%) and errors by type",
           [(f"100 * ({ERR_5XX} or vector(0)) / clamp_min({QUERY_RATE}, 1e-9)", "gateway 5xx %"),
            ("sum by (service, error_type) (rate(rag_errors_total[1m])) * 60", "{{service}} / {{error_type}} (per min)")],
           12, 12, unit="short")
advance(8)

# ---------------------------------------------------------------- 6 Resources
row("6. CPU & memory per service (cAdvisor / docker stats)")
timeseries("6a. CPU utilisation per service (% of one core)",
           [(f'100 * max by ({SVC}) (sum by ({SVC}, job) (rate(container_cpu_usage_seconds_total{{{PROJECT}}}[1m])))',
             f"{{{{{SVC}}}}}")],
           0, 12, unit="percent")
timeseries("6b. Memory working set per service",
           [(f'max by ({SVC}) (sum by ({SVC}, job) (container_memory_working_set_bytes{{{PROJECT}}}))', f"{{{{{SVC}}}}}")],
           12, 12, unit="bytes")
advance(8)

# ---------------------------------------------------------------- 7, 10 LLM
row("7 & 10. LLM tokens & cost")
timeseries("7. Token consumption (tokens/min)",
           [("sum by (type) (rate(rag_tokens_total[1m])) * 60", "{{type}} tokens/min")], 0, 8)
stat("Input tokens (range)", "sum(increase(rag_tokens_total{type=\"input\"}[$__range])) or vector(0)", 8, 4, decimals=0)
stat("Output tokens (range)", "sum(increase(rag_tokens_total{type=\"output\"}[$__range])) or vector(0)", 12, 4, decimals=0)
timeseries("10. Estimated LLM API cost (USD, cumulative)",
           [("sum(rag_llm_cost_usd_total) or vector(0)", "cumulative cost"),
            ("sum(increase(rag_llm_cost_usd_total[5m]))", "cost / 5m")], 16, 8, unit="currencyUSD")
_y[0] += 4
stat("Cost (range, USD)", "sum(increase(rag_llm_cost_usd_total[$__range])) or vector(0)", 8, 8, unit="currencyUSD",
     decimals=5)
_y[0] -= 4
advance(8)

# ---------------------------------------------------------------- 8-9 Ingestion & Qdrant
row("8-9. Ingestion & Qdrant")
timeseries("8. Ingestion throughput (chunks/sec)",
           [("sum by (status) (rate(ingestion_chunks_total[1m]))", "{{status}}"),
            ("sum by (reason) (rate(ingestion_failures_total[1m]))", "failure: {{reason}}")], 0, 8)
timeseries("9a. Qdrant vector count",
           [("max(qdrant_vectors_total)", "points in collection (retrieval/ingestion)"),
            ("max by (node) (collections_vector_total)", "qdrant reported ({{node}})")], 8, 8)
timeseries("9b. Qdrant query latency & storage",
           [('histogram_quantile(0.50, sum by (le) (rate(qdrant_query_latency_seconds_bucket[1m])))', "search P50 (s)"),
            ('histogram_quantile(0.95, sum by (le) (rate(qdrant_query_latency_seconds_bucket[1m])))', "search P95 (s)")],
           16, 8, unit="s")
advance(8)
timeseries("9c. Qdrant storage utilisation",
           [('max by (volume) (docker_volume_size_bytes{volume=~".*qdrant.*"})', "volume {{volume}}"),
            (f'sum by (name) (container_fs_usage_bytes{{{PROJECT}, {SVC}=~"qdrant.*"}})', "container fs {{name}}"),
            ('max by (node) (memory_resident_bytes{job="qdrant"})', "qdrant resident memory {{node}}"),
            ("max(qdrant_vectors_total) * 384 * 4", "raw vector bytes (points x 384 x float32)")],
           0, 12, unit="bytes")
timeseries("Gateway backpressure (in-flight vs capacity)",
           [("sum(gateway_inflight_requests)", "in-flight"),
            ("sum(gateway_max_concurrent_requests)", "total capacity"),
            ('sum(rate(rag_errors_total{service="gateway", error_type="overload_rejected"}[1m]))', "rejected/s")],
           12, 12)
advance(8)

# ---------------------------------------------------------------- Alerts & logs
row("Alerts & logs")
panels.append({
    "type": "table", "title": "Alert status (Prometheus ALERTS)", "id": pid(), "datasource": PROM,
    "gridPos": {"h": 8, "w": 12, "x": 0, "y": _y[0]},
    "targets": [{"datasource": PROM, "expr": "ALERTS", "format": "table", "instant": True, "range": False,
                 "refId": "A"}],
    "transformations": [{"id": "organize", "options": {
        "excludeByName": {"Time": True, "Value": True, "__name__": True, "project": True},
        "indexByName": {"alertname": 0, "alertstate": 1, "severity": 2, "job": 3, "instance": 4}}}],
    "fieldConfig": {"defaults": {}, "overrides": []},
    "options": {"showHeader": True},
})
panels.append({
    "type": "alertlist", "title": "Alert rules (Prometheus-managed)", "id": pid(),
    "gridPos": {"h": 8, "w": 12, "x": 12, "y": _y[0]},
    "options": {"viewMode": "list", "groupMode": "default", "maxItems": 20, "sortOrder": 1,
                "dashboardAlerts": False, "alertInstanceLabelFilter": "", "datasource": "Prometheus",
                "stateFilter": {"firing": True, "pending": True, "noData": False, "normal": False, "error": True}},
})
advance(8)
panels.append({
    "type": "logs", "title": "Logs explorer (filter by service / level / request_id / text)", "id": pid(),
    "datasource": LOKI, "gridPos": {"h": 12, "w": 24, "x": 0, "y": _y[0]},
    "targets": [{"datasource": LOKI, "refId": "A",
                 "expr": '{service=~"$service", level=~"$level"} | request_id=~"$request_id.*" |= "$search"'}],
    "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending", "enableLogDetails": True,
                "prettifyLogMessage": False, "dedupStrategy": "none"},
})
advance(12)
timeseries("Error log volume by service (Loki)",
           [], 0, 24, h=6)
panels[-1]["datasource"] = LOKI
panels[-1]["targets"] = [{"datasource": LOKI, "refId": "A", "legendFormat": "{{service}}",
                          "expr": 'sum by (service) (count_over_time({level=~"ERROR|WARNING"}[1m]))'}]
advance(6)

dashboard = {
    "uid": "ragops-overview",
    "title": "RAGOps - Insurance Policy QA",
    "tags": ["ragops", "mlops"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "5s",
    "time": {"from": "now-30m", "to": "now"},
    "templating": {"list": [
        {"name": "service", "label": "Service", "type": "query", "datasource": LOKI,
         "query": {"label": "service", "stream": "", "type": 1, "refId": "LokiVariableQueryEditor-VariableQuery"},
         "definition": "label_values(service)", "includeAll": True, "allValue": ".+", "multi": True,
         "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "refresh": 2},
        {"name": "level", "label": "Level", "type": "custom", "query": "INFO,WARNING,ERROR",
         "includeAll": True, "allValue": ".+", "multi": True,
         "current": {"selected": True, "text": ["All"], "value": ["$__all"]}},
        {"name": "request_id", "label": "Request ID", "type": "textbox", "query": "",
         "current": {"text": "", "value": ""}},
        {"name": "search", "label": "Text search", "type": "textbox", "query": "",
         "current": {"text": "", "value": ""}},
    ]},
    "annotations": {"list": []},
    "panels": panels,
}

out = Path(__file__).parent / "dashboards" / "ragops-overview.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"Wrote {out} with {len(panels)} panels")
