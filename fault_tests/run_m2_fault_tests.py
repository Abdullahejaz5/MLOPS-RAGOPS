"""Member 2 fault-tolerance tests (#3, #6, #7) against the master docker-compose stack.

    python fault_tests/run_m2_fault_tests.py            # all three
    python fault_tests/run_m2_fault_tests.py --only 3 7

Evidence (HTTP responses, Loki logs by request_id, Prometheus/Alertmanager alert
state, Nginx upstream distribution, container restart counts) is written to
fault_tests/m2_results.txt and fault_tests/evidence/.

Test #7 needs a real GROQ_API_KEY in .env (out-of-scope questions that pass the
similarity threshold must be rejected by the grounded LLM prompt).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
GATEWAY = "http://localhost:8000"
PROM = "http://localhost:9090"
ALERTMANAGER = "http://localhost:9093"
LOKI = "http://localhost:3100"
EVIDENCE = ROOT / "fault_tests" / "evidence"
REPORT = ROOT / "fault_tests" / "m2_results.txt"
ABSTAIN = "Insufficient information in the policy documents to answer this question."
POLICY_QUESTION = "What is the maximum amount reimbursed for replacing a lost passport under the international travel policy?"

lines = []


def log(title: str, body: str):
    block = f"\n{'=' * 70}\n{title}\n{'=' * 70}\n{body}\n"
    print(block, flush=True)
    lines.append(block)


def sh(cmd, env=None, check=True):
    return subprocess.run(cmd, cwd=ROOT, env=env, check=check, capture_output=True, text=True)


def compose_env(**overrides):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in overrides.items()})
    return env


def recreate(services, replicas=1, **env_overrides):
    args = ["docker", "compose", "up", "-d", "--no-deps"]
    for s in services:
        args += ["--scale", f"{s}={replicas}"]
    sh(args + list(services), env=compose_env(**env_overrides))
    wait_for_gateway()


def wait_for_gateway(timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.post(f"{GATEWAY}/query", json={"query": "What does motor insurance cover?"}, timeout=60)
            if r.status_code in (200, 503):
                time.sleep(3)
                return
        except httpx.HTTPError:
            pass
        time.sleep(3)
    raise RuntimeError("gateway not reachable")


def query(q: str, request_id: str = None, timeout=120):
    rid = request_id or f"m2-fault-{uuid.uuid4()}"
    t0 = time.perf_counter()
    r = httpx.post(f"{GATEWAY}/query", json={"query": q, "top_k": 5}, headers={"X-Request-ID": rid}, timeout=timeout)
    return rid, r, round((time.perf_counter() - t0) * 1000, 1)


def loki_logs(request_id: str, wait_s=8, limit=50):
    time.sleep(wait_s)  # promtail shipping delay
    start_ns = int((time.time() - 1800) * 1e9)
    r = httpx.get(f"{LOKI}/loki/api/v1/query_range", params={
        "query": f'{{service=~".+"}} | request_id="{request_id}"', "start": start_ns, "limit": limit,
        "direction": "forward"}, timeout=30)
    entries = []
    for stream in r.json().get("data", {}).get("result", []):
        for _, line in stream["values"]:
            entries.append(line)
    return sorted(entries)


def container_state():
    names = sh(["docker", "compose", "ps", "-a", "-q"]).stdout.split()
    if not names:
        return {}
    data = json.loads(sh(["docker", "inspect", *names]).stdout)
    return {d["Name"].lstrip("/"): {"status": d["State"]["Status"], "restarts": d["RestartCount"],
                                    "oom": d["State"]["OOMKilled"], "exit": d["State"]["ExitCode"]} for d in data}


def prom_alerts():
    data = httpx.get(f"{PROM}/api/v1/alerts", timeout=10).json()["data"]["alerts"]
    return [{"alertname": a["labels"]["alertname"], "state": a["state"], "activeAt": a.get("activeAt"),
             "value": a.get("value")} for a in data]


def gateway_env_is_mock() -> bool:
    out = sh(["docker", "compose", "exec", "-T", "generation", "printenv", "MOCK_LLM"], check=False).stdout.strip()
    return out.lower() == "true"


# --------------------------------------------------------------------------- Test 3
def test_3_llm_unavailable():
    results = []
    scenarios = [
        ("unreachable LLM base URL (timeouts -> bounded retries)",
         {"MOCK_LLM": "false", "GROQ_API_KEY": "gsk_fault_test_dummy_key_123", "LLM_BASE_URL": "http://10.255.255.1:9/v1",
          "LLM_TIMEOUT_S": "3", "LLM_MAX_RETRIES": "2"}),
        ("invalid GROQ_API_KEY against the real Groq endpoint (401, non-retryable)",
         {"MOCK_LLM": "false", "GROQ_API_KEY": "gsk_invalid_fault_test_key_000", "LLM_TIMEOUT_S": "15",
          "LLM_BASE_URL": "https://api.groq.com/openai/v1"}),
    ]
    try:
        for label, env in scenarios:
            recreate(["generation"], **env)
            rid, resp, ms = query(POLICY_QUESTION)
            health = {s: httpx.get(f"http://localhost:{p}/health", timeout=10).status_code
                      for s, p in [("gateway(nginx)", 8000), ("generation(nginx)", 8003)]}
            logs = loki_logs(rid)
            (EVIDENCE / f"test3_{rid}_loki.jsonl").write_text("\n".join(logs), encoding="utf-8")
            retries = sum("LLM call failed" in l for l in logs)
            body = resp.text
            log(f"FAULT TEST #3: LLM API unavailable - {label}",
                f"request_id: {rid}\nPOST /query -> HTTP {resp.status_code} in {ms} ms\n"
                f"Retry-After header: {resp.headers.get('retry-after')}\nBody: {body}\n"
                f"Health after failure: {health}\n"
                f"Loki: {len(logs)} log lines for this request_id, {retries} 'LLM call failed' attempt logs:\n  "
                + "\n  ".join(l[:400] for l in logs))
            assert resp.status_code == 503, "expected graceful HTTP 503"
            assert all(v == 200 for v in health.values()), "service unhealthy after LLM failure"
            assert "gsk_fault_test_dummy_key_123" not in "".join(logs), "API key leaked in logs!"
            results.append(retries)
        assert results[0] == 3, f"expected 3 attempts (1 + 2 retries) on unreachable LLM, saw {results[0]}"
    finally:
        recreate(["generation"])  # restore .env configuration


# --------------------------------------------------------------------------- Test 6
def test_6_high_load(users=200, duration=180, replicas=2):
    recreate(["gateway", "retrieval", "generation", "embedding"], replicas=replicas, MOCK_LLM="true")
    before = container_state()
    started = time.time()
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    prefix = EVIDENCE / f"test6_locust_u{users}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "locust", "-f", str(ROOT / "load_tests" / "locustfile.py"), "--headless",
         "--host", GATEWAY, "-u", str(users), "-r", str(max(1, users // 10)), "-t", f"{duration}s",
         "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    timeline, fired = [], set()
    while proc.poll() is None or time.time() - started < duration + 150:
        alerts = prom_alerts()
        firing = sorted({a["alertname"] for a in alerts if a["state"] == "firing"})
        pending = sorted({a["alertname"] for a in alerts if a["state"] == "pending"})
        fired.update(firing)
        timeline.append(f"t+{int(time.time() - started):4d}s firing={firing} pending={pending}")
        if proc.poll() is not None and {"HighQueryLatency", "HighErrorRate"} <= fired:
            break
        time.sleep(10)
    proc.wait()

    with open(f"{prefix}_stats.csv", newline="", encoding="utf-8") as f:
        agg = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    with open(f"{prefix}_failures.csv", encoding="utf-8") as f:
        failures = f.read()
    am = httpx.get(f"{ALERTMANAGER}/api/v2/alerts", timeout=10).json()
    am_alerts = sorted({(a["labels"]["alertname"], a["status"]["state"]) for a in am})
    (EVIDENCE / "test6_alertmanager_alerts.json").write_text(json.dumps(am, indent=2), encoding="utf-8")

    nginx_logs = sh(["docker", "compose", "logs", "--no-log-prefix", "--since", since, "nginx"]).stdout
    upstreams, statuses = Counter(), Counter()
    for line in nginx_logs.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("message", "").startswith("POST /query"):
            upstreams[entry.get("upstream")] += 1
            statuses[entry.get("status")] += 1
    after = container_state()
    crashed = {n: (before.get(n), s) for n, s in after.items()
               if s["status"] != "running" and before.get(n, {}).get("status") == "running"
               or s["restarts"] > before.get(n, {}).get("restarts", 0) or s["oom"]}

    log("FAULT TEST #6: High concurrent load (backpressure, load balancing, alerts)",
        f"{users} users for {duration}s against {replicas} replicas of gateway/retrieval/generation/embedding "
        f"(MOCK_LLM=true, MAX_CONCURRENT_REQUESTS per gateway replica from .env/default 32)\n"
        f"Locust aggregated: requests={agg['Request Count']}, failures={agg['Failure Count']}, "
        f"median={agg['50%']}ms, avg={float(agg['Average Response Time']):.0f}ms, p95={agg['95%']}ms, "
        f"p99={agg['99%']}ms, rps={float(agg['Requests/s']):.1f}\n"
        f"Locust failures by type:\n{failures}\n"
        f"Nginx /query status codes: {dict(statuses)}\n"
        f"Nginx upstream distribution across gateway replicas: {dict(upstreams)}\n"
        f"Prometheus alert timeline (10s polls):\n  " + "\n  ".join(timeline) + "\n"
        f"Alerts that fired: {sorted(fired)}\nAlertmanager alerts: {am_alerts}\n"
        f"Containers crashed/restarted/OOM during test: {crashed or 'NONE'}")
    assert not crashed, "containers crashed under load"
    assert len([u for u in upstreams if u and "," not in u]) >= replicas, "nginx did not spread load"
    assert {"HighQueryLatency", "HighErrorRate"} <= fired, "expected latency + error-rate alerts to fire"
    recreate(["gateway", "retrieval", "generation", "embedding"], replicas=1)


# --------------------------------------------------------------------------- Test 7
def test_7_no_relevant_context():
    if gateway_env_is_mock():
        recreate(["generation"], MOCK_LLM="false")
    out = []
    for q in ["What is the price of Bitcoin today?", "Does travel insurance cover damage to a spacecraft?"]:
        rid, resp, ms = query(q)
        data = resp.json()
        logs = loki_logs(rid)
        (EVIDENCE / f"test7_{rid}_loki.jsonl").write_text("\n".join(logs), encoding="utf-8")
        llm_called = not any("LLM not called" in l for l in logs)
        out.append(f"Q: {q}\nrequest_id: {rid}\nHTTP {resp.status_code} in {ms} ms\n"
                   f"Response: {json.dumps(data, indent=1)[:1500]}\n"
                   f"Abstention path: {'grounded LLM prompt (context passed threshold)' if llm_called else 'retrieval similarity threshold (LLM not called)'}\n"
                   f"Loki logs:\n  " + "\n  ".join(l[:350] for l in logs))
        assert resp.status_code == 200 and data["abstained"] is True, f"expected abstention for: {q}"
        assert data["answer"] == ABSTAIN and data["citations"] == [], "abstained answer must not cite/hallucinate"
    log("FAULT TEST #7: Relevant context unavailable", "\n\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[3, 6, 7])
    args = ap.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    tests = {3: test_3_llm_unavailable, 6: test_6_high_load, 7: test_7_no_relevant_context}
    failed = []
    for n in args.only:
        try:
            tests[n]()
        except Exception as exc:
            failed.append(n)
            log(f"FAULT TEST #{n}: FAILED", f"{type(exc).__name__}: {exc}")
    header = f"Member 2 fault-tolerance tests - run at {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    existing = REPORT.read_text(encoding="utf-8") if REPORT.exists() and set(args.only) != {3, 6, 7} else ""
    REPORT.write_text(existing + header + "\n".join(lines), encoding="utf-8")
    print(f"\nSaved evidence to {REPORT} and {EVIDENCE}/")
    if failed:
        print(f"FAILED tests: {failed}")
        sys.exit(1)
    print("ALL MEMBER 2 FAULT TESTS PASSED")


if __name__ == "__main__":
    main()
