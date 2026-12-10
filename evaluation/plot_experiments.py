"""Generates comparison tables and Matplotlib charts from evaluation/results/*_summary.json and *_responses.jsonl."""
import json
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path("evaluation/results")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]

SUMMARY_ORDER = ["chunk256_ov10_k5", "chunk512_ov10_k3", "chunk512_ov10_k5_ablation"]
RESPONSE_ORDER = [
    ("chunk256_ov10_k5", 256, 26, 5, 165),
    ("chunk512_ov10_k3", 512, 51, 3, 97),
    ("chunk512_ov10_k5_ablation", 512, 51, 5, 97),
    ("chunk512_ov10_k10", 512, 51, 10, 97),
    ("chunk512_ov0_k5", 512, 0, 5, 97),
    ("chunk1024_ov10_k5", 1024, 102, 5, 67),
]


def main():
    summaries = {}
    for p in sorted(RESULTS_DIR.glob("*_summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        summaries[d["experiment"]] = d

    if summaries:
        ordered = [summaries[k] for k in SUMMARY_ORDER if k in summaries]
        df = pd.DataFrame(ordered)
        df.to_csv(RESULTS_DIR / "all_experiments_comparison.csv", index=False)

        md_lines = [
            "| Config | Chunk Size | Overlap | Top-K | Chunks | Faithfulness | Relevancy | Precision | Recall | Correctness | Abstention | Avg Latency (s) | Avg Input Tokens |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, row in df.iterrows():
            md_lines.append(
                f"| {row['experiment']} | {row.get('chunk_size', '-')} | {row.get('chunk_overlap', '-')} | {row['top_k']} | "
                f"{row.get('total_chunks', '-')} | {row['faithfulness']:.4f} | {row['answer_relevancy']:.4f} | "
                f"{row['context_precision']:.4f} | {row['context_recall']:.4f} | {row['answer_correctness']:.4f} | "
                f"{row['abstention_accuracy']:.2%} | {row['avg_latency_s']:.2f} | {row.get('avg_input_tokens', 0):.0f} |"
            )
        (RESULTS_DIR / "all_experiments_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")
        print("=== RAGAS COMPARISON ===")
        print("\n".join(md_lines))

    # Build Gateway operational comparison across all 6 measured configs
    gw_rows = []
    for name, cs, ov, k, tc in RESPONSE_ORDER:
        rp = RESULTS_DIR / f"{name}_responses.jsonl"
        if not rp.exists():
            continue
        rows = [json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()]
        ans_rows = [r for r in rows if not r["should_abstain"]]
        abs_rows = [r for r in rows if r["should_abstain"]]
        gw_rows.append({
            "config": name.replace("_ablation", ""),
            "chunk_size": cs,
            "overlap": ov,
            "top_k": k,
            "total_chunks": tc,
            "answered_rate": sum(1 for r in ans_rows if not r["abstained"]) / max(1, len(ans_rows)),
            "abstention_acc": sum(1 for r in abs_rows if r["abstained"]) / max(1, len(abs_rows)),
            "avg_latency_s": round(statistics.mean(r["measured_latency_s"] for r in rows), 3),
            "avg_input_tokens": round(statistics.mean(r["input_tokens"] for r in ans_rows), 1),
            "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in rows), 6),
        })
    gw_df = pd.DataFrame(gw_rows)
    gw_df.to_csv(RESULTS_DIR / "gateway_configs_comparison.csv", index=False)

    # Plot 2-panel comparison figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    if summaries:
        labels = ["Config A\n(256, 10%, k=5)", "Config B\n(512, 10%, k=3)", "Config C\n(512, 10%, k=5)"]
        x = range(len(ordered))
        width = 0.15
        for i, m in enumerate(METRICS):
            vals = [r[m] for r in ordered]
            ax1.bar([xi + (i - 2) * width for xi in x], vals, width=width, label=m.replace("_", " ").title())
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0.0, 1.05)
        ax1.set_ylabel("Ragas Score (0 - 1)")
        ax1.set_title("Ragas Quality Metrics Across Chunk Size & Top-K")
        ax1.grid(True, axis="y", alpha=0.3)
        ax1.legend(fontsize=8, loc="upper left")

    if not gw_df.empty:
        cfg_labels = [f"{r['chunk_size']}/ov{r['overlap']}/k{r['top_k']}" for _, r in gw_df.iterrows()]
        bars = ax2.bar(cfg_labels, gw_df["avg_input_tokens"], color="#2563eb", alpha=0.8, width=0.5, label="Avg Input Tokens")
        ax2.set_ylabel("Avg Input Tokens / Query", color="#2563eb")
        ax2.set_title("Token Consumption, Cost & Retrieval Coverage (6 Configs)")
        ax2.tick_params(axis="x", rotation=20)
        ax2.grid(True, axis="y", alpha=0.3)
        for b, tok in zip(bars, gw_df["avg_input_tokens"]):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 80, f"{tok:.0f}", ha="center", va="bottom", fontsize=8)

        ax2_r = ax2.twinx()
        ax2_r.plot(cfg_labels, gw_df["answered_rate"] * 100, color="#16a34a", marker="o", linewidth=2, label="Answerable Coverage (%)")
        ax2_r.set_ylabel("Answerable Coverage (%)", color="#16a34a")
        ax2_r.set_ylim(0, 115)

    plt.tight_layout()
    out_img = RESULTS_DIR / "ragas_experiments_comparison.png"
    plt.savefig(out_img, dpi=180)
    print(f"\nSaved chart to {out_img}")


if __name__ == "__main__":
    main()
