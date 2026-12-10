"""Runs Step M automated parameter experiments across Chunk Size, Overlap, and Top-K."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

QDRANT_URL = "http://localhost:6333"
INGEST_URL = "http://localhost:8005/ingest"
COLLECTION_NAME = "insurance_policies"
POLICY_DIR = Path("data/policies")
ABLATION_SUBSET = Path("evaluation/ablation_subset.json")

# 7 unique configurations covering all 3 required parameter axes on the stratified subset
# Shared baseline: chunk_size=512, overlap=10% (51), top_k=5
EXPERIMENTS: List[Tuple[str, int, int, int, bool]] = [
    ("chunk512_ov10_k5_ablation", 512, 51, 5, False), # Baseline (ablation slice)
    ("chunk512_ov10_k3", 512, 51, 3, False),          # Top-K = 3 (no re-ingest)
    ("chunk512_ov10_k10", 512, 51, 10, False),        # Top-K = 10 (no re-ingest)
    ("chunk256_ov10_k5", 256, 26, 5, False),          # Chunk size = 256
    ("chunk1024_ov10_k5", 1024, 102, 5, False),       # Chunk size = 1024
    ("chunk512_ov0_k5", 512, 0, 5, False),            # Overlap = 0%
    ("chunk512_ov20_k5", 512, 102, 5, False),         # Overlap = 20%
    ("chunk512_ov10_k5", 512, 51, 5, True),           # Full 50-question Baseline
]


def reset_and_ingest(chunk_size: int, chunk_overlap: int) -> int:
    print(f"\n>>> Resetting Qdrant collection '{COLLECTION_NAME}' for chunk_size={chunk_size}, overlap={chunk_overlap}...", flush=True)
    client = QdrantClient(url=QDRANT_URL, timeout=30.0)
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        time.sleep(2)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        shard_number=2,
        replication_factor=2,
        write_consistency_factor=1,
    )

    total_chunks = 0
    for pdf in sorted(POLICY_DIR.glob("*.pdf")):
        print(f"  Ingesting {pdf.name} (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...", flush=True)
        with pdf.open("rb") as f:
            resp = httpx.post(
                INGEST_URL,
                params={"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
                files={"file": (pdf.name, f, "application/pdf")},
                timeout=300.0,
            )
        resp.raise_for_status()
        data = resp.json()
        total_chunks += data["chunks_indexed"]
        print(f"    -> indexed={data['chunks_indexed']}, latency_ms={data['latency_ms']}", flush=True)
    print(f">>> Collection ready with {total_chunks} total chunks.\n", flush=True)
    return total_chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="Optional subset of experiment names to run")
    parser.add_argument("--judge-model", default="openai/gpt-oss-120b")
    parser.add_argument("--skip-initial-reingest", action="store_true", help="Assume Qdrant already holds chunk512_ov10")
    parser.add_argument("--skip-ragas", action="store_true", help="Only collect Gateway responses and abstention metrics")
    args = parser.parse_args()

    selected = [e for e in EXPERIMENTS if not args.only or e[0] in args.only]
    current_index_cfg = (512, 51) if args.skip_initial_reingest else None

    for name, chunk_size, chunk_overlap, top_k, is_full in selected:
        summary_file = Path("evaluation/results") / f"{name}_summary.json"
        if summary_file.exists():
            print(f"Skipping {name} (already completed: {summary_file})", flush=True)
            continue

        if current_index_cfg != (chunk_size, chunk_overlap):
            chunks_count = reset_and_ingest(chunk_size, chunk_overlap)
            current_index_cfg = (chunk_size, chunk_overlap)
        else:
            client = QdrantClient(url=QDRANT_URL, timeout=15.0)
            chunks_count = client.get_collection(COLLECTION_NAME).points_count or 0

        cmd = [
            sys.executable,
            "-u",
            "evaluation/evaluate_ragas.py",
            "--name", name,
            "--top-k", str(top_k),
            "--judge-model", args.judge_model,
        ]
        if not is_full and ABLATION_SUBSET.exists():
            cmd.extend(["--subset", str(ABLATION_SUBSET)])
        if args.skip_ragas:
            cmd.append("--skip-ragas")

        print(f"Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

        if summary_file.exists():
            s = json.loads(summary_file.read_text(encoding="utf-8"))
            s["chunk_size"] = chunk_size
            s["chunk_overlap"] = chunk_overlap
            s["total_chunks"] = chunks_count
            summary_file.write_text(json.dumps(s, indent=2), encoding="utf-8")

    # Restore baseline (512, 51) if the last experiment changed the index
    if current_index_cfg != (512, 51):
        reset_and_ingest(512, 51)


if __name__ == "__main__":
    main()
