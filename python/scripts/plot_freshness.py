"""Phase 3: feature freshness - lag from an action entering the stream to its features being
readable in Redis - at several replay speeds.

Reads results/raw/freshness_<speedup>.csv (go/cmd/consumer -freshness, 1-in-50 sampled) and
writes results/phase3_freshness.csv (one row per speed) and results/phase3_freshness.png.
All runs replay the same two days (2022-04-10..11, 1,443,213 events).

Run from python/:  uv run python scripts/plot_freshness.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import pandas as pd
from plot_faiss import INK_2, SURFACE, count_label, log_axis

from recsys.config import RESULTS_DIR

N_EVENTS = 937_273 + 505_940  # actions + impressions replayed per run
# Reference palette, categorical slots 1-4 in fixed order (validated adjacent pairs).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def ms_label(v: float) -> str:
    return f"{v:g} ms" if v < 1000 else f"{v / 1000:g} s"


def load() -> dict[int, pd.DataFrame]:
    runs = {}
    for p in sorted((RESULTS_DIR / "raw").glob("freshness_*.csv")):
        if m := re.fullmatch(r"freshness_(\d+)\.csv", p.name):
            runs[int(m.group(1))] = pd.read_csv(p)
    return dict(sorted(runs.items()))


def main() -> None:
    runs = load()
    rows = []
    for speedup, d in runs.items():
        wall_s = (d["wall_unix_ms"].max() - d["wall_unix_ms"].min()) / 1000
        lag = d["lag_ms"]
        rows.append({"speedup": speedup, "events_per_s": round(N_EVENTS / wall_s), "samples": len(d),
                     "p50_ms": lag.quantile(0.5), "p90_ms": lag.quantile(0.9), "p99_ms": lag.quantile(0.99),
                     "max_ms": lag.max()})
    summary = pd.DataFrame(rows).round(2)
    summary.to_csv(RESULTS_DIR / "phase3_freshness.csv", index=False)
    print(summary.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for (speedup, d), color, row in zip(runs.items(), COLORS, rows):
        t = pd.to_datetime(d["event_ts"], unit="ms").dt.floor("30min")
        p99 = d.groupby(t)["lag_ms"].quantile(0.99)
        ax1.plot(p99.index, p99.values, color=color, lw=1.5,
                 label=f"{speedup:,}× ({row['events_per_s'] / 1e3:.0f}k events/s)")
    ax1.set_yscale("log")
    log_axis(ax1.yaxis, ms_label)
    ax1.set_title("p99 lag over the replay (per 30 min of event time)")
    ax1.set_xlabel("Event time (2022-04-10 to 04-11)")
    ax1.set_ylabel("Event in stream → features readable")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8, title="Replay speed",
               title_fontsize=8)
    ax1.xaxis.set_major_locator(plt.matplotlib.dates.HourLocator(byhour=[0, 12]))
    ax1.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m-%d\n%H:%M"))

    ax2.plot(summary["events_per_s"], summary["p99_ms"], color=INK_2, lw=1.5, marker="o", ms=6,
             markeredgecolor=SURFACE, markeredgewidth=1.2, label="p99")
    ax2.plot(summary["events_per_s"], summary["p50_ms"], color=INK_2, lw=1.5, ls=(0, (4, 3)), marker="o", ms=5,
             markerfacecolor=SURFACE, label="p50")
    for _, r in summary.iterrows():
        ax2.annotate(ms_label(round(r["p99_ms"], 1)), (r["events_per_s"], r["p99_ms"]), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=8, color=INK_2)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    log_axis(ax2.xaxis, count_label)
    log_axis(ax2.yaxis, ms_label)
    ax2.set_title("Lag vs throughput")
    ax2.set_xlabel("Replay throughput (events/s, log scale)")
    ax2.set_ylim(1, 900)
    ax2.legend(loc="upper left", fontsize=8, handlelength=3.5)
    fig.suptitle("Feature freshness: one consumer, Redis Streams + Redis feature store on one machine",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "phase3_freshness.png", dpi=150)
    print(f"wrote {RESULTS_DIR / 'phase3_freshness.png'}")


if __name__ == "__main__":
    main()
