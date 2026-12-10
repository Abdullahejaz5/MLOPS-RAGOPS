import subprocess
import time
from pathlib import Path
import httpx

INGEST_URL = "http://localhost:8005/ingest"
INGEST_HEALTH = "http://localhost:8005/health"
EMBED_URL = "http://localhost:8001/embed"
QDRANT_NODE1 = "http://localhost:6333"
COLLECTION = "insurance_policies"
REPORT_PATH = Path("fault_tests/m1_results.txt")

lines = []


def log_result(title: str, body: str):
    block = f"\n{'='*60}\n{title}\n{'='*60}\n{body}\n"
    print(block)
    lines.append(block)


def test_4_invalid_pdf():
    invalid_path = Path("data/invalid_test.pdf")
    if not invalid_path.exists():
        invalid_path.write_text("This is not a valid PDF file", encoding="utf-8")

    with invalid_path.open("rb") as f:
        resp = httpx.post(INGEST_URL, files={"file": ("invalid_test.pdf", f, "application/pdf")}, timeout=30.0)
    health = httpx.get(INGEST_HEALTH, timeout=10.0)

    log_result(
        "FAULT TEST #4: Invalid Document Uploaded",
        f"POST /ingest HTTP {resp.status_code}: {resp.json()}\n"
        f"GET /health after failure HTTP {health.status_code}: {health.json()}",
    )
    assert resp.status_code == 400, "Expected HTTP 400 for invalid PDF"
    assert health.status_code == 200, "Ingestion crashed after invalid PDF!"


def test_5_duplicate_pdf():
    pdfs = sorted(Path("data/policies").glob("*.pdf"))
    assert pdfs, "No PDFs in data/policies/"
    sample_pdf = pdfs[0]

    before = httpx.get(f"{QDRANT_NODE1}/collections/{COLLECTION}", timeout=10.0).json()["result"]["points_count"]
    with sample_pdf.open("rb") as f:
        resp = httpx.post(INGEST_URL, files={"file": (sample_pdf.name, f, "application/pdf")}, timeout=120.0)
    after = httpx.get(f"{QDRANT_NODE1}/collections/{COLLECTION}", timeout=10.0).json()["result"]["points_count"]

    data = resp.json()
    log_result(
        "FAULT TEST #5: Duplicate Document Uploaded",
        f"Re-uploaded: {sample_pdf.name}\n"
        f"Response HTTP {resp.status_code}: {data}\n"
        f"Qdrant points before: {before} -> after: {after}",
    )
    assert data["chunks_indexed"] == 0 and data["skipped_duplicates"] > 0, "Duplicates were not skipped!"
    assert before == after, "Qdrant vector count changed on duplicate upload!"


def test_2_qdrant_node_failure():
    vec = httpx.post(EMBED_URL, json={"texts": ["motor insurance flood coverage"]}, timeout=30.0).json()["embeddings"][0]

    print("Stopping qdrant-node-2...")
    subprocess.run(["docker", "stop", "qdrant-node-2"], check=True)
    time.sleep(2)

    try:
        search_resp = httpx.post(
            f"{QDRANT_NODE1}/collections/{COLLECTION}/points/search",
            json={"vector": vec, "limit": 3, "with_payload": True},
            timeout=15.0,
        )
        hits = search_resp.json().get("result", [])
        top_sources = [(h["payload"].get("document_id"), h["payload"].get("page"), round(h["score"], 4)) for h in hits]
        log_result(
            "FAULT TEST #2: Qdrant Node 2 Stopped (Failover Check)",
            f"qdrant-node-2 stopped. Querying qdrant-node-1 HTTP {search_resp.status_code}\n"
            f"Returned {len(hits)} hits: {top_sources}",
        )
        assert search_resp.status_code == 200 and len(hits) > 0, "Qdrant failover search failed!"
    finally:
        print("Restarting qdrant-node-2...")
        subprocess.run(["docker", "start", "qdrant-node-2"], check=True)
        time.sleep(4)


if __name__ == "__main__":
    test_4_invalid_pdf()
    test_5_duplicate_pdf()
    test_2_qdrant_node_failure()
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nALL 3 AUTOMATED TESTS PASSED! Saved evidence to {REPORT_PATH}")