import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_groq import ChatGroq
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

load_dotenv()


class ServiceEmbeddings(Embeddings):
    """Calls the already-running Embedding microservice so host RAM stays free."""

    def __init__(self, url: str = "http://localhost:8001/embed"):
        self.url = url

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        resp = httpx.post(self.url, json={"texts": texts}, timeout=60.0)
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def load_questions() -> List[Dict[str, Any]]:
    questions: List[Dict[str, Any]] = []
    for path in [Path("evaluation/questions_m1.json"), Path("evaluation/questions_m2.json")]:
        if path.exists():
            questions.extend(json.loads(path.read_text(encoding="utf-8")))
            print(f"Loaded {path}")
    if not questions:
        raise FileNotFoundError("No evaluation question files found!")
    return questions


def query_gateway_with_retry(gateway_url: str, question: str, top_k: int, max_attempts: int = 8) -> Dict[str, Any]:
    url = f"{gateway_url.rstrip('/')}/query"
    for attempt in range(1, max_attempts + 1):
        start = time.perf_counter()
        try:
            resp = httpx.post(
                url,
                json={"query": question, "top_k": top_k},
                timeout=120.0,
            )
            elapsed_s = time.perf_counter() - start
            if resp.status_code == 200:
                data = resp.json()
                data["measured_latency_s"] = round(elapsed_s, 3)
                return data
            retry_after = float(resp.headers.get("Retry-After", 15))
            wait_s = max(retry_after, min(45.0, 12.0 * attempt))
            print(f"    HTTP {resp.status_code} (attempt {attempt}/{max_attempts}); sleeping {wait_s:.0f}s...")
            time.sleep(wait_s)
        except httpx.HTTPError as exc:
            wait_s = min(45.0, 10.0 * attempt)
            print(f"    Request error {exc} (attempt {attempt}/{max_attempts}); sleeping {wait_s:.0f}s...")
            time.sleep(wait_s)
    raise RuntimeError(f"Gateway failed after {max_attempts} attempts for query: {question[:60]}")


def load_cached_responses(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["id"]] = rec
    return cached


def main():
    parser = argparse.ArgumentParser(description="Automated RAGOps Evaluation with Ragas + Groq")
    parser.add_argument("--name", default="baseline", help="Experiment name (e.g., chunk512_ov10_k5)")
    parser.add_argument("--gateway-url", default="http://localhost:8000", help="API Gateway base URL")
    parser.add_argument("--top-k", type=int, default=5, help="top_k chunks to retrieve")
    parser.add_argument("--judge-model", default=os.getenv("RAGAS_JUDGE_MODEL", os.getenv("LLM_MODEL", "openai/gpt-oss-20b")), help="Groq model for Ragas judge")
    parser.add_argument("--subset", default=None, help="Optional JSON file of question IDs for stratified ablation")
    parser.add_argument("--query-delay", type=float, default=12.0, help="Seconds to wait after each LLM-invoking query to respect Groq TPM")
    parser.add_argument("--skip-ragas", action="store_true", help="Only collect gateway answers and abstention accuracy")
    args = parser.parse_args()

    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise EnvironmentError("GROQ_API_KEY missing in .env")

    questions = load_questions()
    if args.subset:
        keep_ids = set(json.loads(Path(args.subset).read_text(encoding="utf-8")))
        questions = [q for q in questions if q["id"] in keep_ids]
        print(f"Filtered to {len(questions)} stratified questions from {args.subset}")
    out_dir = Path("evaluation/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{args.name}_responses.jsonl"
    cached = load_cached_responses(cache_path)

    print(f"Running '{args.name}' on {len(questions)} questions (top_k={args.top_k}, cached={len(cached)})...")

    all_records: List[Dict[str, Any]] = []
    with cache_path.open("a", encoding="utf-8") as cache_f:
        for idx, q in enumerate(questions, 1):
            qid = q["id"]
            if qid in cached:
                rec = cached[qid]
            else:
                print(f"  [{idx}/{len(questions)}] {qid} ({q['category']})")
                res = query_gateway_with_retry(args.gateway_url, q["question"], args.top_k)
                timings = res.get("timings_ms") or {}
                rec = {
                    "id": qid,
                    "category": q["category"],
                    "question": q["question"],
                    "ground_truth": q["ground_truth"],
                    "should_abstain": q["should_abstain"],
                    "answer": res.get("answer", ""),
                    "abstained": bool(res.get("abstained", False)),
                    "citations": res.get("citations", []),
                    "retrieved_contexts": res.get("retrieved_contexts") or [],
                    "measured_latency_s": res["measured_latency_s"],
                    "input_tokens": int(timings.get("input_tokens", 0) or 0),
                    "output_tokens": int(timings.get("output_tokens", 0) or 0),
                    "estimated_cost_usd": float(timings.get("estimated_cost_usd", 0.0) or 0.0),
                }
                cache_f.write(json.dumps(rec) + "\n")
                cache_f.flush()
                if rec["input_tokens"] > 0 and idx < len(questions):
                    # Pace dynamically to stay comfortably under 8,000 TPM on Groq free tier
                    pace = max(args.query_delay, (rec["input_tokens"] + rec["output_tokens"]) / 115.0)
                    time.sleep(min(pace, 45.0))
                else:
                    time.sleep(0.25)
            all_records.append(rec)

    answerable_samples: List[SingleTurnSample] = []
    answerable_rows: List[Dict[str, Any]] = []
    abstention_rows: List[Dict[str, Any]] = []

    for rec in all_records:
        if rec["should_abstain"]:
            abstention_rows.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "question": rec["question"],
                    "abstained": rec["abstained"],
                    "answer": rec["answer"],
                    "latency_s": rec["measured_latency_s"],
                }
            )
        else:
            contexts = rec["retrieved_contexts"] or ["No context retrieved."]
            answerable_samples.append(
                SingleTurnSample(
                    user_input=rec["question"],
                    response=rec["answer"],
                    retrieved_contexts=contexts,
                    reference=rec["ground_truth"],
                )
            )
            answerable_rows.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "latency_s": rec["measured_latency_s"],
                    "input_tokens": rec["input_tokens"],
                    "output_tokens": rec["output_tokens"],
                    "estimated_cost_usd": rec["estimated_cost_usd"],
                }
            )

    if abstention_rows:
        abs_df = pd.DataFrame(abstention_rows)
        abs_df.to_csv(out_dir / f"{args.name}_abstention.csv", index=False)
        abstention_acc = float(abs_df["abstained"].mean())
        print(f"\nAbstention Accuracy ({len(abs_df)} questions): {abstention_acc:.2%}")
    else:
        abstention_acc = 0.0

    if args.skip_ragas:
        print("Skipping Ragas scoring (--skip-ragas).")
        return

    if answerable_samples:
        print(f"\nScoring {len(answerable_samples)} answerable questions with Ragas (judge={args.judge_model})...")
        llm = LangchainLLMWrapper(
            ChatGroq(
                api_key=groq_key,
                model=args.judge_model,
                temperature=0,
                max_tokens=2048,
                max_retries=5,
                timeout=60,
            )
        )
        embeddings = LangchainEmbeddingsWrapper(ServiceEmbeddings())
        metrics = [
            Faithfulness(),
            AnswerRelevancy(strictness=1),
            ContextPrecision(),
            ContextRecall(),
            AnswerCorrectness(),
        ]
        ragas_dataset = EvaluationDataset(samples=answerable_samples)
        result = evaluate(
            dataset=ragas_dataset,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            run_config=RunConfig(max_workers=1, max_retries=5, timeout=120),
        )
        scores_df = result.to_pandas()
        meta_df = pd.DataFrame(answerable_rows)
        full_df = pd.concat([meta_df, scores_df], axis=1)
        full_df.to_csv(out_dir / f"{args.name}_ragas.csv", index=False)

        summary = {
            "experiment": args.name,
            "top_k": args.top_k,
            "faithfulness": round(float(full_df["faithfulness"].mean(skipna=True)), 4),
            "answer_relevancy": round(float(full_df["answer_relevancy"].mean(skipna=True)), 4),
            "context_precision": round(float(full_df["context_precision"].mean(skipna=True)), 4),
            "context_recall": round(float(full_df["context_recall"].mean(skipna=True)), 4),
            "answer_correctness": round(float(full_df["answer_correctness"].mean(skipna=True)), 4),
            "avg_latency_s": round(float(full_df["latency_s"].mean()), 3),
            "avg_input_tokens": round(float(full_df["input_tokens"].mean()), 1),
            "avg_output_tokens": round(float(full_df["output_tokens"].mean()), 1),
            "total_cost_usd": round(float(full_df["estimated_cost_usd"].sum()), 6),
            "abstention_accuracy": round(abstention_acc, 4),
            "n_answerable": len(full_df),
            "n_abstain": len(abstention_rows),
        }
        summary_path = out_dir / f"{args.name}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
