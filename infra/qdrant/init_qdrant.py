import os
import time
import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "insurance_policies")
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "384"))


def wait_for_cluster(url: str, min_peers: int = 2, timeout_s: int = 60) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{url}/cluster", timeout=3.0)
            if resp.status_code == 200:
                data = resp.json().get("result", {})
                peers = data.get("peers", {})
                if data.get("status") == "enabled" and len(peers) >= min_peers:
                    print(f"Qdrant cluster ready with {len(peers)} peers: {list(peers.keys())}")
                    return
        except Exception:
            pass
        print("Waiting for Qdrant 2-node cluster to form...")
        time.sleep(2)
    raise RuntimeError("Timed out waiting for Qdrant cluster peers.")


def ensure_collection() -> None:
    wait_for_cluster(QDRANT_URL, min_peers=2)
    client = QdrantClient(url=QDRANT_URL, timeout=15.0)
    existing = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME in existing:
        print(f"Collection '{COLLECTION_NAME}' already exists.")
    else:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            shard_number=2,
            replication_factor=2,
            write_consistency_factor=1,
        )
        print(f"Created distributed collection '{COLLECTION_NAME}' (shards=2, replication=2).")

    info = client.get_collection(COLLECTION_NAME)
    print("Collection config:", info.config.params)


if __name__ == "__main__":
    ensure_collection()