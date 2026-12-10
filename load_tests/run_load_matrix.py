"""Section 8 scalability matrix runner.

For each replica count (1, 2, 4) of the stateless services (gateway, retrieval,
generation, embedding) and each load level (1, 10, 25, 50, 100 users) it runs a
headless Locust test, samples `docker stats` for CPU/memory, and writes one row
per cell to load_tests/results/summary_<mode>.csv.

    # Infrastructure scaling (15 cells, simulated LLM):
    python load_tests/run_load_matrix.py --mode mock
    # Small documented real-Groq run (respects free-tier RPM/TPM limits):
    python load_tests/run_load_matrix.py --mode real --replicas 1 --users 1 3 --duration 60

Never mix mock and real numbers: they are stored in separate CSV files.
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "load_tests" / "results"
SCALABLE = ["gateway", "retrieval", "generation", "embedding"]
TRACKED = SCALABLE + ["nginx", "qdrant-node-1", "qdrant-node-2"]
HOST = "http://localhost:8000"
NAME_RE = re.compile(r"^mlops-ragops-(?P<svc>[a-z0-9-]+?)-\d+$")


def sh(cmd, env=None, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, env=env, check=check, capture_output=True, text=True)


def scale(replicas: int, mock: bool):
    env = dict(os.environ, MOCK_LLM="true" if mock else "false")
    args = ["docker", "compose", "up", "-d", "--no-deps"]
    for svc in SCALABLE:
        args += ["--scale", f"{svc}={replicas}"]
    # Compose recreates generation automatically if MOCK_LLM changed (config hash).
    sh(args + SCALABLE, env=env)
    wait_healthy(replicas)


def wait_healthy(replicas: int, timeout_s: int = 240):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = sh(["docker", "ps", "--format", "{{.Names}} {{.Status}}"]).stdout
        healthy = defaultdict(int)
        for line in out.splitlines():
            name, _, status = line.partition(" ")
            m = NAME_RE.match(name)
            if m and "(healthy)" in status:
                healthy[m.group("svc")] += 1
        if all(healthy[s] >= replicas for s in SCALABLE):
            print(f"All services healthy at {replicas} replica(s): {dict(healthy)}", flush=True)
            time.sleep(8)  # let Nginx (valid=5s) and Prometheus DNS SD pick up replicas
            warmup()
            return
        time.sleep(3)
    raise RuntimeError(f"Services did not become healthy at {replicas} replicas")


def warmup(n: int = 8):
    for i in range(n):
        try:
            httpx.post(f"{HOST}/query", json={"query": "What does motor insurance cover?", "top_k": 5}, timeout=60)
        except httpx.HTTPError:
            pass


class StatsSampler(threading.Thread):
    """Samples `docker stats` and aggregates CPU% / memory per compose service."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = defaultdict(lambda: {"cpu": [], "mem": []})
        self._stop_evt = threading.Event()

    @staticmethod
    def _mem_mib(text: str) -> float:
        used = text.split("/")[0].strip()
        m = re.match(r"([\d.]+)\s*([KMG]i?B|B)", used)
        if not m:
            return 0.0
        val, unit = float(m.group(1)), m.group(2)
        factor = {"B": 1 / 2**20, "KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1024}
        return val * factor.get(unit, 1)

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                                     capture_output=True, text=True, timeout=30).stdout
            except subprocess.TimeoutExpired:
                continue
            per_svc = defaultdict(lambda: [0.0, 0.0])
            for line in out.splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = row.get("Name", "")
                m = NAME_RE.match(name)
                svc = m.group("svc") if m else name
                if svc not in TRACKED:
                    continue
                per_svc[svc][0] += float(row.get("CPUPerc", "0%").rstrip("%") or 0)
                per_svc[svc][1] += self._mem_mib(row.get("MemUsage", "0B / 0B"))
            for svc, (cpu, mem) in per_svc.items():
                self.samples[svc]["cpu"].append(cpu)
                self.samples[svc]["mem"].append(mem)
            self._stop_evt.wait(3)

    def stop(self):
        self._stop_evt.set()

    def summary(self):
        res = {}
        for svc in TRACKED:
            s = self.samples.get(svc)
            res[f"cpu_pct_{svc}"] = round(statistics.mean(s["cpu"]), 1) if s and s["cpu"] else 0.0
            res[f"mem_mib_{svc}"] = round(statistics.mean(s["mem"]), 1) if s and s["mem"] else 0.0
        res["cpu_pct_online_total"] = round(sum(res[f"cpu_pct_{s}"] for s in SCALABLE + ["nginx"]), 1)
        res["mem_mib_online_total"] = round(sum(res[f"mem_mib_{s}"] for s in SCALABLE + ["nginx"]), 1)
        return res


def run_cell(mode: str, replicas: int, users: int, duration: int) -> dict:
    prefix = RESULTS / "raw" / f"{mode}_r{replicas}_u{users}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    spawn_rate = max(1, users // 5)
    sampler = StatsSampler()
    sampler.start()
    started = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "locust", "-f", str(ROOT / "load_tests" / "locustfile.py"), "--headless",
         "--host", HOST, "-u", str(users), "-r", str(spawn_rate), "-t", f"{duration}s",
         "--csv", str(prefix), "--only-summary", "--stop-timeout", "30", "--loglevel", "WARNING"],
        cwd=ROOT, capture_output=True, text=True,
    )
    sampler.stop()
    sampler.join(timeout=40)
    if proc.returncode not in (0, 1):  # 1 = some requests failed, still valid data
        print(proc.stderr[-2000:])
        raise RuntimeError(f"Locust failed for {mode} r={replicas} u={users}")

    with open(f"{prefix}_stats.csv", newline="", encoding="utf-8") as f:
        agg = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    total = int(agg["Request Count"])
    failures = int(agg["Failure Count"])
    row = {
        "mode": mode,
        "replicas": replicas,
        "users": users,
        "duration_s": duration,
        "requests": total,
        "failures": failures,
        "error_rate_pct": round(100 * failures / total, 2) if total else 0.0,
        "throughput_rps": round(float(agg["Requests/s"]), 2),
        "avg_latency_ms": round(float(agg["Average Response Time"]), 1),
        "p50_latency_ms": float(agg["50%"] or 0),
        "p95_latency_ms": float(agg["95%"] or 0),
        "p99_latency_ms": float(agg["99%"] or 0),
        "max_latency_ms": round(float(agg["Max Response Time"]), 1),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
    }
    row.update(sampler.summary())
    print(json.dumps({k: row[k] for k in list(row)[:13]}), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mock", "real"], default="mock")
    ap.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--users", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    ap.add_argument("--duration", type=int, default=60, help="seconds per cell")
    ap.add_argument("--cooldown", type=int, default=10)
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS / f"summary_{args.mode}.csv"
    rows = []
    for replicas in args.replicas:
        scale(replicas, mock=(args.mode == "mock"))
        for users in args.users:
            print(f"\n=== mode={args.mode} replicas={replicas} users={users} ===", flush=True)
            rows.append(run_cell(args.mode, replicas, users, args.duration))
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            time.sleep(args.cooldown)
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
