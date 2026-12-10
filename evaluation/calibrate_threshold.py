"""Calibrates the Retrieval SIMILARITY_THRESHOLD used for abstention.

For every evaluation question it embeds the query (through the Nginx embedding
LB on :8001), searches Qdrant (:6333) and records the top-1 cosine score. It
prints the score distribution for answerable vs should-abstain questions and the
accuracy of candidate thresholds, with and without the BGE query instruction.

    python evaluation/calibrate_threshold.py
"""
import json
import statistics
from pathlib import Path

import httpx

EMBED_URL = "http://localhost:8001/embed"
SEARCH_URL = "http://localhost:6333/collections/insurance_policies/points/search"
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EXTRA_OUT_OF_SCOPE = [
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "What is the weather in Lahore tomorrow?",
    "Explain quantum entanglement.",
    "Does health insurance cover dental braces for pets?",
]


def top_score(query: str, prefix: str) -> float:
    vec = httpx.post(EMBED_URL, json={"texts": [prefix + query]}, timeout=30).json()["embeddings"][0]
    hits = httpx.post(SEARCH_URL, json={"vector": vec, "limit": 1}, timeout=30).json()["result"]
    return hits[0]["score"] if hits else 0.0


def main():
    questions = []
    for path in sorted(Path("evaluation").glob("questions_m*.json")):
        questions += json.loads(path.read_text(encoding="utf-8"))
    questions += [{"id": f"extra_{i}", "question": q, "should_abstain": True} for i, q in enumerate(EXTRA_OUT_OF_SCOPE)]

    for label, prefix in [("raw query", ""), ("BGE instruction", BGE_INSTRUCTION)]:
        pos, neg = [], []
        for q in questions:
            s = top_score(q["question"], prefix)
            (neg if q["should_abstain"] else pos).append((s, q["id"], q["question"]))
        print(f"\n===== {label} =====")
        print(f"answerable  (n={len(pos)}): min={min(pos)[0]:.4f} mean={statistics.mean(s for s, *_ in pos):.4f}")
        print(f"abstain     (n={len(neg)}): max={max(neg)[0]:.4f} mean={statistics.mean(s for s, *_ in neg):.4f}")
        print("lowest answerable:", [(round(s, 4), i) for s, i, _ in sorted(pos)[:4]])
        print("highest abstain:  ", [(round(s, 4), i) for s, i, _ in sorted(neg, reverse=True)[:4]])
        for t in [0.45, 0.50, 0.55, 0.60, 0.62, 0.65, 0.68, 0.70]:
            tp = sum(s >= t for s, *_ in pos)
            tn = sum(s < t for s, *_ in neg)
            print(f"  threshold {t:.2f}: answerable kept {tp}/{len(pos)}, abstain caught {tn}/{len(neg)}, "
                  f"accuracy {(tp + tn) / (len(pos) + len(neg)):.2%}")


if __name__ == "__main__":
    main()
