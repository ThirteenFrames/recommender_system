"""Phase 1: matrix factorization (BPR) under the shared retrieval protocol.

1. For each embedding size, train on train and track valid recall every few epochs.
2. Pick (dim, epochs) by standard/valid recall@1000, the same rule as the popularity baseline.
3. Refit on train + valid with that config, report test, save embeddings to artifacts/mf/.

Cold users (no positives in the history) fall back to the chosen popularity baseline.
Run from python/:  uv run python scripts/train_mf.py
"""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from recsys.baselines import fit_popularity
from recsys.config import ARTIFACTS_DIR, RESULTS_DIR
from recsys.data import load_processed
from recsys.evaluation import evaluate, load_tasks, save_results
from recsys.mf import MFConfig, mf_scorer, positive_pairs, train_bpr

DIMS = [32, 64, 128]
EPOCHS = 30
EVAL_EVERY = 3
FALLBACK_WINDOW_DAYS = 3  # popularity_3d, the baseline chosen on valid
SELECT = ("standard", "valid", 1000)
CURVE_FILE = RESULTS_DIR / "phase1_mf_training.csv"
OUT_DIR = ARTIFACTS_DIR / "mf"


def scorer_for(model, task, known_users):
    user_emb, item_emb = model.embeddings()
    fallback = fit_popularity(task.history, task.n_items, FALLBACK_WINDOW_DAYS)
    return mf_scorer(user_emb, item_emb, known_users, fallback)


def main() -> None:
    n_users = len(load_processed("users"))  # user ids are dense: 0..n_users-1
    tasks = load_tasks()
    valid = [t for t in tasks if t.split == "valid"]
    test = [t for t in tasks if t.split == "test"]

    # 1. Sweep embedding size on train, scoring valid along the way.
    users, items = positive_pairs(valid[0].history)
    curve = []
    for dim in DIMS:
        cfg = MFConfig(dim=dim, epochs=EPOCHS)

        def on_epoch(epoch, model, loss):
            if epoch % EVAL_EVERY:
                return
            for task in valid:
                rows = evaluate(f"mf_d{dim}", task, scorer_for(model, task, users))
                curve.append(rows.assign(epoch=epoch, loss=round(loss, 5)))

        train_bpr(users, items, n_users, valid[0].n_items, cfg, on_epoch)
    curve = pd.concat(curve, ignore_index=True)
    curve.to_csv(CURVE_FILE, index=False)

    # 2. Select on standard/valid recall@1000.
    log, split, k = SELECT
    sel = curve[(curve["log"] == log) & (curve["split"] == split) & (curve["k"] == k)]
    best = sel.loc[sel["recall"].idxmax()]
    cfg = MFConfig(dim=int(best["model"].removeprefix("mf_d")), epochs=int(best["epoch"]))
    print(f"\nselected dim={cfg.dim} epochs={cfg.epochs} ({log}/{split} recall@{k} = {best['recall']:.4f})")
    name = "mf_bpr"
    chosen_valid = curve[(curve["model"] == best["model"]) & (curve["epoch"] == best["epoch"])]
    results = [chosen_valid.drop(columns=["epoch", "loss"]).assign(model=name)]

    # 3. Refit on train + valid, report test, save embeddings.
    users, items = positive_pairs(test[0].history)
    model = train_bpr(users, items, n_users, test[0].n_items, cfg)
    for task in test:
        results.append(evaluate(name, task, scorer_for(model, task, users)))
        print(f"  {task.log}/{task.split}: {(~np.isin(task.users, users)).mean():.1%} of users cold")
    results = pd.concat(results, ignore_index=True)
    save_results(results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    user_emb, item_emb = model.embeddings()
    np.save(OUT_DIR / "user_emb.npy", user_emb)
    np.save(OUT_DIR / "item_emb.npy", item_emb)
    np.save(OUT_DIR / "known_users.npy", np.unique(users))
    (OUT_DIR / "config.json").write_text(json.dumps(
        {**asdict(cfg), "history": "train+valid", "fallback": f"popularity_{FALLBACK_WINDOW_DAYS}d"}, indent=2))

    print(results.pivot_table(index=["log", "split"], columns="k", values="recall").to_string(float_format="{:.4f}".format))
    print(f"wrote {CURVE_FILE}, results, and {OUT_DIR}")


if __name__ == "__main__":
    main()
