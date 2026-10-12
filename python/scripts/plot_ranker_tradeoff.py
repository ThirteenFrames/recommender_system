"""Plot the ranker's accuracy-vs-cost trade-off and mark the exported size.

Reads results/phase2_ranker_curve.csv (AUC per tree count, from scripts/train_ranker.py) and
results/phase2_ranker_cost.csv (rank-stage model cost per request, from go/cmd/benchranker);
writes results/phase2_ranker_tradeoff.png.

Run from python/:  uv run python scripts/plot_ranker_tradeoff.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import pandas as pd
from plot_faiss import INK_2, SURFACE, log_axis, us_label

from recsys.config import ARTIFACTS_DIR, RESULTS_DIR

# Categorical slots 1-2: the two evaluation logs.
COLORS = {"standard": "#2a78d6", "random": "#eb6834"}


def main() -> None:
    curve = pd.read_csv(RESULTS_DIR / "phase2_ranker_curve.csv")
    cost = pd.read_csv(RESULTS_DIR / "phase2_ranker_cost.csv")
    meta = json.loads((ARTIFACTS_DIR / "ranker" / "meta.json").read_text())
    chosen, best = meta["n_trees"], meta["n_trees_best"]
    valid = curve[curve["split"] == "valid"].merge(cost, on="n_trees")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for log, d in valid.groupby("log"):
        d = d.sort_values("n_trees")
        for ax, x in ((ax1, "n_trees"), (ax2, "p99_us")):
            ax.plot(d[x], d["auc"], color=COLORS[log], lw=1.5, marker="o", ms=5, markeredgecolor=SURFACE,
                    markeredgewidth=1, label=f"{log} log, valid")
    std = valid[valid["log"] == "standard"].set_index("n_trees")
    ax1.axhspan(std["auc"].max() - 0.001, std["auc"].max(), color=COLORS["standard"], alpha=0.08, lw=0)
    ax1.annotate("within 0.001 of best", (std.index.max(), std["auc"].max() - 0.001), textcoords="offset points",
                 xytext=(-4, 4), ha="right", fontsize=8, color=INK_2)

    for ax, x in ((ax1, chosen), (ax2, cost.set_index("n_trees").loc[chosen, "p99_us"])):
        ax.axvline(x, color=INK_2, lw=0.8, ls=(0, (3, 3)))
    ax1.annotate(f"exported: {chosen} trees", (chosen, valid["auc"].max()), textcoords="offset points",
                 xytext=(-4, 0), ha="right", va="top", fontsize=8, color=INK_2)
    for n in (chosen, best):  # direct labels on the cost panel for the two models discussed
        r = std.loc[n]
        ax2.annotate(f"{n} trees\n{us_label(r['p99_us'])}, AUC {r['auc']:.4f}", (r["p99_us"], r["auc"]),
                     textcoords="offset points", xytext=(-6, -26), ha="right" if n == best else "left",
                     fontsize=8, color=INK_2)

    ax1.set_xscale("log")
    log_axis(ax1.xaxis, lambda v: f"{v:g}")
    ax1.set_xlabel("Number of trees (log scale)")
    ax1.set_ylabel("Validation AUC")
    ax1.set_title("Accuracy flattens early")
    ax2.set_xscale("log")
    log_axis(ax2.xaxis, us_label)
    ax2.set_xlabel("Model cost per request, p99 (100 candidates, log scale)")
    ax2.set_title("Accuracy against serving cost")
    ax1.legend(loc="lower right", bbox_to_anchor=(1, 0.08), fontsize=8)
    fig.suptitle("LightGBM ranker: how many trees are worth serving", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "phase2_ranker_tradeoff.png", dpi=150)
    print(f"wrote {RESULTS_DIR / 'phase2_ranker_tradeoff.png'}")


if __name__ == "__main__":
    main()
