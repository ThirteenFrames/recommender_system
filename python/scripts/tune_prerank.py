"""Phase 2: choose the pre-rank weight on valid, report test, save it for export.

Funnel being measured: retrieve the top 1000 by MF dot product (seen videos masked), then
pre-rank with dot + w * log1p(popularity) and keep 100. The metric is recall@100 after the
cut; w = 0 is "just take retrieval's top 100", and recall@1000 at retrieval is the ceiling.
Cold users skip pre-rank (their candidates are the popularity list already).

Valid uses an MF model retrained on train only (the exported one has seen valid);
test uses the exported train+valid model. Selection: standard/valid recall@100.

Run from python/:  uv run python scripts/tune_prerank.py   (then export_artifacts.py)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from recsys.baselines import fit_popularity, popularity_counts
from recsys.config import ARTIFACTS_DIR, RESULTS_DIR
from recsys.data import load_processed
from recsys.evaluation import load_tasks, rank
from recsys.metrics import recall_at_k
from recsys.mf import MFConfig, mf_scorer, positive_pairs, train_bpr
from recsys.prerank import PRERANK_K, RETRIEVE_K, prerank

WEIGHTS = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
MF_DIR = ARTIFACTS_DIR / "mf"
RESULTS_FILE = RESULTS_DIR / "phase2_prerank.csv"


def funnel_rows(task, user_emb, item_emb, known_users, window) -> list[dict]:
    fallback = fit_popularity(task.history, task.n_items, window)
    candidates = rank(task, mf_scorer(user_emb, item_emb, known_users, fallback), k=RETRIEVE_K)
    pop = popularity_counts(task.history, task.n_items, window)
    warm = np.isin(task.users, known_users)
    ceiling = recall_at_k(candidates, task.truth, [RETRIEVE_K])[RETRIEVE_K].mean()
    rows = []
    for w in WEIGHTS:
        top = candidates[:, :PRERANK_K].copy()
        top[warm] = prerank(candidates[warm], user_emb[task.users[warm]], item_emb, pop, w)
        r = recall_at_k(top, task.truth, [PRERANK_K])[PRERANK_K].mean()
        rows.append({"log": task.log, "split": task.split, "weight": w, "recall_at_100": round(float(r), 5),
                     "retrieval_recall_at_1000": round(float(ceiling), 5), "n_users": len(task.users)})
    return rows


def main() -> None:
    cfg_json = json.loads((MF_DIR / "config.json").read_text())
    window = int(cfg_json["fallback"].removeprefix("popularity_").removesuffix("d"))
    cfg = MFConfig(**{k: cfg_json[k] for k in ("dim", "epochs", "lr", "l2", "batch_size", "seed")})
    n_users = len(load_processed("users"))
    tasks = load_tasks()
    rows = []

    valid = [t for t in tasks if t.split == "valid"]
    users, items = positive_pairs(valid[0].history)
    print(f"retraining MF on train only ({cfg.dim}d, {cfg.epochs} epochs) for tuning...")
    model = train_bpr(users, items, n_users, valid[0].n_items, cfg)
    u_emb, i_emb = model.embeddings()
    for task in valid:
        rows += funnel_rows(task, u_emb, i_emb, np.unique(users), window)

    sel = pd.DataFrame(rows)
    sel = sel[sel["log"] == "standard"]
    best = float(sel.loc[sel["recall_at_100"].idxmax(), "weight"])
    print(f"selected weight {best} on standard/valid")

    u_emb, i_emb = np.load(MF_DIR / "user_emb.npy"), np.load(MF_DIR / "item_emb.npy")
    known = np.load(MF_DIR / "known_users.npy")
    for task in (t for t in tasks if t.split == "test"):
        rows += funnel_rows(task, u_emb, i_emb, known, window)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_FILE, index=False)
    (MF_DIR / "prerank.json").write_text(json.dumps({"weight_log_pop": best, "retrieve_k": RETRIEVE_K,
                                                     "prerank_k": PRERANK_K}, indent=2))
    print(out.pivot_table(index=["log", "split"], columns="weight", values="recall_at_100")
          .to_string(float_format="{:.4f}".format))
    print(out.groupby(["log", "split"])["retrieval_recall_at_1000"].first().to_string())
    print(f"wrote {RESULTS_FILE} and {MF_DIR / 'prerank.json'}")


if __name__ == "__main__":
    main()
