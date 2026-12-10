"""One-shot loader: uploads every PDF in POLICY_DIR to the Ingestion service.

Used by the `data-loader` compose service so `docker compose up --build -d`
gives a queryable system. Idempotent: Ingestion de-duplicates chunks by
SHA-256/UUIDv5, so re-running only reports skipped duplicates.
"""
import os
import sys
import time
from pathlib import Path

import httpx

INGEST_URL = os.getenv("INGEST_URL", "http://ingestion:8004/ingest")
HEALTH_URL = INGEST_URL.rsplit("/", 1)[0] + "/health"
POLICY_DIR = Path(os.getenv("POLICY_DIR", "/data/policies"))


def wait_for_ingestion(timeout_s: int = 300) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if httpx.get(HEALTH_URL, timeout=3.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        print("Waiting for ingestion service...", flush=True)
        time.sleep(3)
    raise RuntimeError("Ingestion service did not become healthy")


def main() -> int:
    pdfs = sorted(POLICY_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {POLICY_DIR}")
        return 1
    wait_for_ingestion()
    failures = 0
    for pdf in pdfs:
        for attempt in range(3):
            try:
                with pdf.open("rb") as f:
                    resp = httpx.post(
                        INGEST_URL,
                        files={"file": (pdf.name, f, "application/pdf")},
                        headers={"X-Request-ID": f"data-loader-{pdf.stem}"},
                        timeout=600.0,
                    )
                print(f"{pdf.name}: HTTP {resp.status_code} -> {resp.json()}", flush=True)
                if resp.status_code == 200:
                    break
            except httpx.HTTPError as exc:
                print(f"{pdf.name}: attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(5)
        else:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
