"""Comparative graphs for the Section 8 scalability matrix.

Reads load_tests/results/summary_<mode>.csv and writes PNGs comparing 1 vs 2 vs 4
replicas: throughput, average & P95 latency, error rate, CPU and memory.

    python load_tests/plot_load_results.py --mode mock
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
COLORS = {1: "#4C72B0", 2: "#DD8452", 4: "#55A868"}


def line_panel(ax, df, col, title, ylabel):
    for replicas, grp in df.groupby("replicas"):
        grp = grp.sort_values("users")
        ax.plot(grp["users"], grp[col], marker="o", linewidth=2, color=COLORS.get(replicas),
                label=f"{replicas} replica{'s' if replicas > 1 else ''}")
    ax.set_title(title)
    ax.set_xlabel("Concurrent users")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(df["users"].unique()))
    ax.grid(alpha=0.3)
    ax.legend()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mock", "real"], default="mock")
    args = ap.parse_args()

    df = pd.read_csv(RESULTS / f"summary_{args.mode}.csv")
    label = "simulated LLM (MOCK_LLM=true)" if args.mode == "mock" else "real Groq LLM"

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    line_panel(axes[0, 0], df, "throughput_rps", "Throughput", "Requests / second")
    line_panel(axes[0, 1], df, "avg_latency_ms", "Average latency", "ms")
    line_panel(axes[0, 2], df, "p95_latency_ms", "P95 latency", "ms")
    line_panel(axes[1, 0], df, "error_rate_pct", "Error rate", "% failed requests")
    line_panel(axes[1, 1], df, "cpu_pct_online_total", "CPU (online services + nginx)", "% of one core (sum)")
    line_panel(axes[1, 2], df, "mem_mib_online_total", "Memory (online services + nginx)", "MiB (sum)")
    fig.suptitle(f"RAG scalability: 1 vs 2 vs 4 replicas - {label}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = RESULTS / f"scalability_{args.mode}.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")

    # Per-service CPU at peak load, to show where the bottleneck is.
    services = ["gateway", "retrieval", "generation", "embedding", "nginx"]
    peak = df[df["users"] == df["users"].max()].set_index("replicas")
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    peak[[f"cpu_pct_{s}" for s in services]].rename(columns=lambda c: c.replace("cpu_pct_", "")).plot.bar(ax=ax1)
    ax1.set_title(f"CPU per service at {int(df['users'].max())} users")
    ax1.set_ylabel("% of one core (sum over replicas)")
    ax1.set_xlabel("Replicas")
    ax1.grid(alpha=0.3, axis="y")
    peak[[f"mem_mib_{s}" for s in services]].rename(columns=lambda c: c.replace("mem_mib_", "")).plot.bar(ax=ax2)
    ax2.set_title(f"Memory per service at {int(df['users'].max())} users")
    ax2.set_ylabel("MiB (sum over replicas)")
    ax2.set_xlabel("Replicas")
    ax2.grid(alpha=0.3, axis="y")
    fig2.tight_layout()
    out2 = RESULTS / f"resources_by_service_{args.mode}.png"
    fig2.savefig(out2, dpi=120)
    print(f"Wrote {out2}")

    cols = ["replicas", "users", "requests", "throughput_rps", "avg_latency_ms", "p95_latency_ms",
            "error_rate_pct", "cpu_pct_online_total", "mem_mib_online_total"]
    (RESULTS / f"summary_{args.mode}.md").write_text(df[cols].to_markdown(index=False), encoding="utf-8")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
