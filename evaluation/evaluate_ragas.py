import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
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


def load_questions() -> List[Dict[str, Any]]:
    questions: List[Dict[str, Any]] = []
    for path in [Path("evaluation/questions_m1.json"), Path("evaluation/questions_m2.json")]:
        if path.exists():
            questions.extend(json.loads(path.read_text(encoding="utf-8")))
            print(f"Loaded {path}")
    if not questions:
        raise FileNotFoundError("No evaluation question files found!")
    return questions


def query_gateway(gateway_url: str, question: str, top_k: int) -> Dict[str, Any]:
    start = time.perf_counter()
    resp = httpx.post(
        f"{gateway_url.rstrip('/')}/query",
        json={"query": question, "top_k": top_k},
        timeout=60.0,
    )
    elapsed_s = time.perf_counter() - start
    resp.raise_for_status()
    data = resp.json()
    data["measured_latency_s"] = round(elapsed_s, 3)
    return data


def main():
    parser = argparse.ArgumentParser(description="Automated RAGOps Evaluation with Ragas + Groq")
    parser.add_argument("--name", default="baseline", help="Experiment name (e.g., chunk512_ov10_k5)")
    parser.add_argument("--gateway-url", default="http://localhost:8000", help="API Gateway base URL")
    parser.add_argument("--top-k", type=int, default=5, help="top_k chunks to retrieve")
    args = parser.parse_args()

    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise EnvironmentError("GROQ_API_KEY missing in .env")

    questions = load_questions()
    print(f"Running '{args.name}' on {len(questions)} questions (top_k={args.top_k})...")

    answerable_samples: List[SingleTurnSample] = []
    answerable_rows: List[Dict[str, Any]] = []
    abstention_rows: List[Dict[str, Any]] = []

    for idx, q in enumerate(questions, 1):
        print(f"  [{idx}/{len(questions)}] {q['id']} ({q['category']})")
        res = query_gateway(args.gateway_url, q["question"], args.top_k)

        if q["should_abstain"]:
            abstention_rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "abstained": res.get("abstained", False),
                    "answer": res.get("answer", ""),
                    "latency_s": res["measured_latency_s"],
                }
            )
        else:
            contexts = res.get("retrieved_contexts") or ["No context retrieved."]
            answerable_samples.append(
                SingleTurnSample(
                    user_input=q["question"],
                    response=res.get("answer", ""),
                    retrieved_contexts=contexts,
                    reference=q["ground_truth"],
                )
            )
            answerable_rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "latency_s": res["measured_latency_s"],
                }
            )
        time.sleep(0.3)

    out_dir = Path("evaluation/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Abstention Accuracy (Unanswerable + Irrelevant)
    if abstention_rows:
        abs_df = pd.DataFrame(abstention_rows)
        abs_df.to_csv(out_dir / f"{args.name}_abstention.csv", index=False)
        abstention_acc = float(abs_df["abstained"].mean())
        print(f"\nAbstention Accuracy ({len(abs_df)} questions): {abstention_acc:.2%}")
    else:
        abstention_acc = 0.0

    # 2. Ragas Quality Metrics (Answerable questions)
    if answerable_samples:
        llm = LangchainLLMWrapper(
            ChatGroq(
                api_key=groq_key,
                model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
                temperature=0,
            )
        )
        embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
        )
        metrics = [
            Faithfulness(),
            AnswerRelevancy(),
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
            run_config=RunConfig(max_workers=2, max_retries=5, timeout=90),
        )
        scores_df = result.to_pandas()
        meta_df = pd.DataFrame(answerable_rows)
        full_df = pd.concat([meta_df, scores_df], axis=1)
        full_df.to_csv(out_dir / f"{args.name}_ragas.csv", index=False)

        summary = {
            "experiment": args.name,
            "top_k": args.top_k,
            "faithfulness": round(float(full_df["faithfulness"].mean()), 4),
            "answer_relevancy": round(float(full_df["answer_relevancy"].mean()), 4),
            "context_precision": round(float(full_df["context_precision"].mean()), 4),
            "context_recall": round(float(full_df["context_recall"].mean()), 4),
            "answer_correctness": round(float(full_df["answer_correctness"].mean()), 4),
            "avg_latency_s": round(float(full_df["latency_s"].mean()), 3),
            "abstention_accuracy": round(abstention_acc, 4),
        }
        summary_path = out_dir / f"{args.name}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()