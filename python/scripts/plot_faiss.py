"""Plot the FAISS benchmark (results/phase1_faiss.csv).

- phase1_faiss_recall_latency.png: index recall vs p99 latency, real catalog and largest synthetic one
- phase1_faiss_scaling.png: p99 latency vs catalog size, exact vs HNSW at the cheapest ef reaching TARGET_RECALL

Run from python/:  uv run python scripts/plot_faiss.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from recsys.config import RESULTS_DIR

TARGET_RECALL = 0.95

# Reference palette, light mode: categorical slots 1-2 and text/surface tokens.
EXACT, HNSW = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "font.size": 9, "legend.frameon": False,
})


def count_label(v: float) -> str:
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    return f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


def log_axis(axis, fmt) -> None:
    """Log axis labelled only at 1-2-5 steps, in readable units instead of 10^n."""
    axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_formatter(NullFormatter())


def us_label(us: float) -> str:
    return f"{us / 1000:.1f} ms" if us >= 1000 else f"{us:.0f} µs"


def recall_latency(bench: pd.DataFrame, path=RESULTS_DIR / "phase1_faiss_recall_latency.png",
                   title: str = "HNSW vs exact search (FAISS): recall against tail latency") -> None:
    catalogs = [("real", bench.loc[bench["catalog"] == "real", "n_items"].iloc[0]),
                ("synthetic", bench["n_items"].max())]
    ks = sorted(bench["k"].unique())
    fig, axes = plt.subplots(len(catalogs), len(ks), figsize=(10, 7.5), sharey=True)
    ymin = max(0.0, bench["index_recall"].min() - 0.05)
    for r, (catalog, n) in enumerate(catalogs):
        for c, k in enumerate(ks):
            ax = axes[r, c]
            d = bench[(bench["catalog"] == catalog) & (bench["n_items"] == n) & (bench["k"] == k)]
            h, e = d[d["index"] == "hnsw"].sort_values("ef_search"), d[d["index"] == "exact"].iloc[0]
            ax.plot(h["p99_us"], h["index_recall"], color=HNSW, lw=1.5, marker="o", ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label="HNSW (M=32)")
            ax.plot([e["p99_us"]], [1.0], color=EXACT, marker="D", ms=7, ls="none",
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label="Exact (flat)")
            for _, p in h.iloc[[0, -1]].iterrows():  # label the ends of the ef sweep only
                ax.annotate(f"ef={int(p['ef_search'])}", (p["p99_us"], p["index_recall"]),
                            textcoords="offset points", xytext=(6, -12), fontsize=8, color=INK_2)
            ax.annotate(f"exact {us_label(e['p99_us'])}", (e["p99_us"], 1.0), textcoords="offset points",
                        xytext=(-6, 7), ha="right", fontsize=8, color=INK_2)
            ax.axhline(TARGET_RECALL, color=INK_2, lw=0.8, ls=(0, (3, 3)))
            ax.set_xscale("log")
            log_axis(ax.xaxis, us_label)
            ax.set_ylim(ymin, 1.03)
            name = "Real catalog" if catalog == "real" else "Synthetic catalog"
            ax.set_title(f"{name}, {n:,} items · k={k}")
            ax.set_xlabel("p99 latency per query (µs, log scale)")
            if c == 0:
                ax.set_ylabel("Index recall (overlap with exact top k)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle(f"{title} (1 thread, 1 query at a time)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def scaling(bench: pd.DataFrame, path=RESULTS_DIR / "phase1_faiss_scaling.png",
            title: str = "Where HNSW starts to pay off (FAISS): tail latency vs catalog size") -> None:
    ks = sorted(bench["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(10, 4), sharey=True)
    for ax, k in zip(axes, ks):
        d = bench[bench["k"] == k]
        exact = d[d["index"] == "exact"].sort_values("n_items")
        hnsw = (d[(d["index"] == "hnsw") & (d["index_recall"] >= TARGET_RECALL)]
                .sort_values("p99_us").groupby("n_items").head(1).sort_values("n_items"))
        ax.plot(exact["n_items"], exact["p99_us"], color=EXACT, lw=1.5, marker="D", ms=6,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label="Exact (flat)")
        ax.plot(hnsw["n_items"], hnsw["p99_us"], color=HNSW, lw=1.5, marker="o", ms=6,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"HNSW, cheapest ef with recall ≥ {TARGET_RECALL}")
        # Direct-label the largest catalog: exact above its point, HNSW below, so equal values don't collide.
        for s, dy in ((exact, 6), (hnsw, -14)):
            if len(s):
                p = s.iloc[-1]
                ax.annotate(us_label(p["p99_us"]), (p["n_items"], p["p99_us"]), textcoords="offset points",
                            xytext=(-8, dy), ha="right", fontsize=8, color=INK_2)
        missing = sorted(set(exact["n_items"]) - set(hnsw["n_items"]))
        if missing:
            ax.text(0.02, 0.02, f"HNSW never reached {TARGET_RECALL} at n = " + ", ".join(f"{m:,}" for m in missing),
                    transform=ax.transAxes, fontsize=8, color=INK_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_axis(ax.xaxis, count_label)
        log_axis(ax.yaxis, us_label)
        ax.set_title(f"k={k}")
        ax.set_xlabel("Catalog size (items, log scale)")
    axes[0].set_ylabel("p99 latency per query (µs, log scale)")
    axes[0].legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    bench = pd.read_csv(RESULTS_DIR / "phase1_faiss.csv")
    recall_latency(bench)
    scaling(bench)
    print(f"wrote plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
