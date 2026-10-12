"""Phase 1: popularity baselines (plus a random sanity check) under the shared retrieval protocol.

Pick the window on valid; test is refitted on train + valid and reported once.
Run from python/:  uv run python scripts/baseline_popularity.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from recsys.baselines import fit_popularity, fit_random
from recsys.evaluation import RESULTS_FILE, evaluate, load_tasks, save_results

WINDOWS = {"popularity_all": None, "popularity_7d": 7, "popularity_3d": 3, "popularity_1d": 1}


def main() -> None:
    rows = []
    for task in load_tasks():
        rows.append(evaluate("random", task, fit_random(task.n_items)))
        for name, days in WINDOWS.items():
            rows.append(evaluate(name, task, fit_popularity(task.history, task.n_items, days)))
    results = pd.concat(rows, ignore_index=True)
    save_results(results)

    table = results.pivot_table(index=["log", "split", "model"], columns="k", values="recall")
    print(table.to_string(float_format="{:.4f}".format))
    valid = results[(results["log"] == "standard") & (results["split"] == "valid") & (results["k"] == 1000)]
    best = valid.loc[valid["recall"].idxmax(), "model"]
    print(f"\nbest on standard/valid by recall@1000: {best}")
    print(f"wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()
