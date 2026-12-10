"""Docker stats exporter (fallback for cAdvisor).

cAdvisor cannot read per-container metrics when Docker uses the containerd image
store (Docker Desktop default: "failed to identify the read-write layer ID").
This exporter reads the Docker Engine API through the socket and publishes the
same metric names/labels cAdvisor uses, so the Grafana CPU/memory panels work
with either source:
  container_cpu_usage_seconds_total{name, container_label_com_docker_compose_*}
  container_memory_working_set_bytes{...}
  container_spec_memory_limit_bytes{...}
plus docker_volume_size_bytes{volume} (Qdrant storage utilisation).
"""
import asyncio
import os
import time

import httpx
from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, CounterMetricFamily, GaugeMetricFamily

SOCKET = os.getenv("DOCKER_SOCKET", "/var/run/docker.sock")
PROJECT = os.getenv("COMPOSE_PROJECT", "mlops-ragops")
INTERVAL_S = float(os.getenv("COLLECT_INTERVAL_S", "5"))
VOLUME_INTERVAL_S = float(os.getenv("VOLUME_INTERVAL_S", "60"))
PORT = int(os.getenv("PORT", "9417"))

LABELS = ["name", "container_label_com_docker_compose_project", "container_label_com_docker_compose_service"]
snapshot = {"containers": [], "volumes": {}}


async def collect_containers(http: httpx.AsyncClient):
    containers = (await http.get("/containers/json", params={
        "filters": f'{{"label":["com.docker.compose.project={PROJECT}"]}}'})).json()

    async def one(c):
        try:
            s = (await http.get(f"/containers/{c['Id']}/stats", params={"stream": "false", "one-shot": "true"},
                                timeout=10)).json()
        except Exception:
            return None
        mem = s.get("memory_stats") or {}
        stats = mem.get("stats") or {}
        inactive = stats.get("inactive_file", stats.get("total_inactive_file", 0))
        labels = c.get("Labels") or {}
        return {
            "labels": [c["Names"][0].lstrip("/"), labels.get("com.docker.compose.project", ""),
                       labels.get("com.docker.compose.service", "")],
            "cpu_s": ((s.get("cpu_stats") or {}).get("cpu_usage") or {}).get("total_usage", 0) / 1e9,
            "mem": max(0, mem.get("usage", 0) - inactive),
            "limit": mem.get("limit", 0),
        }

    results = await asyncio.gather(*(one(c) for c in containers))
    snapshot["containers"] = [r for r in results if r]


async def collect_volumes(http: httpx.AsyncClient):
    df = (await http.get("/system/df", params={"type": "volume"}, timeout=60)).json()
    snapshot["volumes"] = {
        v["Name"]: (v.get("UsageData") or {}).get("Size", -1) for v in df.get("Volumes") or []
        if (v.get("Labels") or {}).get("com.docker.compose.project") == PROJECT
    }


class DockerCollector:
    def collect(self):
        cpu = CounterMetricFamily("container_cpu_usage_seconds_total", "Cumulative CPU time (docker stats)", labels=LABELS)
        mem = GaugeMetricFamily("container_memory_working_set_bytes", "Working set memory (docker stats)", labels=LABELS)
        lim = GaugeMetricFamily("container_spec_memory_limit_bytes", "Memory limit (docker stats)", labels=LABELS)
        for c in snapshot["containers"]:
            cpu.add_metric(c["labels"], c["cpu_s"])
            mem.add_metric(c["labels"], c["mem"])
            lim.add_metric(c["labels"], c["limit"])
        vol = GaugeMetricFamily("docker_volume_size_bytes", "Size of compose volumes", labels=["volume"])
        for name, size in snapshot["volumes"].items():
            vol.add_metric([name], size)
        yield from (cpu, mem, lim, vol)


async def main():
    REGISTRY.register(DockerCollector())
    start_http_server(PORT)
    print(f"docker-stats-exporter listening on :{PORT} (project={PROJECT})", flush=True)
    transport = httpx.AsyncHTTPTransport(uds=SOCKET)
    last_volumes = 0.0
    async with httpx.AsyncClient(transport=transport, base_url="http://docker", timeout=15) as http:
        while True:
            try:
                await collect_containers(http)
                if time.time() - last_volumes > VOLUME_INTERVAL_S:
                    await collect_volumes(http)
                    last_volumes = time.time()
            except Exception as exc:  # keep exporting the last snapshot
                print(f"collection error: {exc}", flush=True)
            await asyncio.sleep(INTERVAL_S)


if __name__ == "__main__":
    asyncio.run(main())
