"""Plot the Phase 2 serving benchmarks.

- phase2_retrieval_recall_latency.png / phase2_retrieval_scaling.png: exact vs HNSW in Go
  (results/phase2_retrieval.csv, from go/cmd/benchretrieval), same charts as the FAISS ones.
- phase2_latency.png: per-stage p50/p99 against offered load, exact vs HNSW retrieval
  (results/phase2_latency.csv, from go/cmd/loadgen -summary).

Run from python/:  uv run python scripts/plot_phase2.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import pandas as pd
from plot_faiss import EXACT, HNSW, INK_2, SURFACE, count_label, log_axis, recall_latency, scaling, us_label

from recsys.config import RESULTS_DIR

BUDGET_US = 50_000
STAGES = [("retrieve", "Retrieve (1000)"), ("prerank", "Pre-rank (1000 → 100)"),
          ("rerank", "Re-rank (100 → 50)"), ("total", "Total, server side")]
# Color follows the entity: categorical slots 1-3 in fixed order.
COLORS = {"exact": EXACT, "hnsw": HNSW, "exact+features": "#1baf7a", "exact+features+ranker": "#eda100"}


def latency_vs_load(summary: pd.DataFrame, stages=STAGES, path=RESULTS_DIR / "phase2_latency.png",
                    title: str = "Serving latency per stage under load: exact vs HNSW retrieval") -> None:
    fig, axes = plt.subplots(1, len(stages), figsize=(3.25 * len(stages), 4), sharex=True)
    for ax, (stage, stage_title) in zip(axes, stages):
        for label, d in summary.groupby("label"):
            d = d.sort_values("offered_rps")
            if d[f"{stage}_p99_us"].max() < 1:  # stage not run for this setup (e.g. passthrough rank)
                continue
            color = COLORS.get(label, INK_2)
            ax.plot(d["offered_rps"], d[f"{stage}_p99_us"], color=color, lw=1.5, marker="o", ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"{label} p99")
            ax.plot(d["offered_rps"], d[f"{stage}_p50_us"], color=color, lw=1.5, ls=(0, (4, 3)), marker="o",
                    ms=5, markerfacecolor=SURFACE, markeredgecolor=color, label=f"{label} p50")
            last = d.iloc[-1]
            ax.annotate(us_label(last[f"{stage}_p99_us"]), (last["offered_rps"], last[f"{stage}_p99_us"]),
                        textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=8, color=INK_2)
        if stage == "total":
            ax.axhline(BUDGET_US, color=INK_2, lw=0.8, ls=(0, (3, 3)))
            ax.annotate("50 ms budget", (summary["offered_rps"].min(), BUDGET_US), textcoords="offset points",
                        xytext=(2, -11), fontsize=8, color=INK_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_axis(ax.xaxis, count_label)
        log_axis(ax.yaxis, us_label)
        ax.set_title(stage_title)
        ax.set_xlabel("Offered load (req/s, log scale)")
    axes[0].set_ylabel("Latency (log scale)")
    # One legend for all panels, taken from the last (total), which shows every series.
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=8, handlelength=3.5)
    fig.suptitle(f"{title} (server, load generator and Redis on one machine)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    go = pd.read_csv(RESULTS_DIR / "phase2_retrieval.csv")
    recall_latency(go, RESULTS_DIR / "phase2_retrieval_recall_latency.png", "HNSW vs exact search in Go")
    scaling(go, RESULTS_DIR / "phase2_retrieval_scaling.png", "Where HNSW starts to pay off in Go: tail latency vs catalog size")
    phase2 = pd.read_csv(RESULTS_DIR / "phase2_latency.csv")
    latency_vs_load(phase2)
    phase3_file = RESULTS_DIR / "phase3_serving_latency.csv"
    if phase3_file.exists():
        phase3 = pd.read_csv(phase3_file)
        phase3 = phase3[phase3["label"].isin(COLORS)]  # the per-request item-read variant stays in the CSV only
        both = pd.concat([phase2[phase2["label"] == "exact"], phase3], ignore_index=True)
        latency_vs_load(both, [("features", "Feature store read"), ("retrieve", "Retrieve (1000)"),
                               ("rank", "Rank (LightGBM, 100)"), ("total", "Total, server side")],
                        RESULTS_DIR / "phase3_serving_latency.png", "Serving with the feature store and the LightGBM ranker")
    print(f"wrote Phase 2 plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
