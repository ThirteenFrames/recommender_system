"""The retrieval evaluation protocol shared by every Phase 1 model (and the Go comparison).

For each (log, split):
- history: the standard-log rows a model may be fitted on. Valid is scored with a model fitted
  on train; test with a model refitted on train + valid. The random-exposure log is never
  history, only an evaluation target.
- users:   everyone with at least one positive in that log's split, cold users included.
- truth:   each user's distinct positive videos in that log's split.
- seen:    every video the user viewed in the history. These are masked out of the ranking
           for every model alike; only 1-1.6% of eval positives are rewatches.

A model is a scorer: score(user_ids) -> (len(user_ids), n_items) array, higher is better.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import RESULTS_DIR
from .data import load_processed
from .metrics import recall_at_k

KS = [10, 50, 100, 500, 1000]
LOGS = ("standard", "random")
EVAL_SPLITS = ("valid", "test")
HISTORY_SPLITS = {"valid": ("train",), "test": ("train", "valid")}
RESULTS_FILE = RESULTS_DIR / "phase1_retrieval.csv"
RESULT_COLUMNS = ["model", "log", "split", "k", "recall", "n_users"]

Scorer = Callable[[np.ndarray], np.ndarray]


@dataclass
class EvalTask:
    log: str
    split: str
    n_items: int
    history: pd.DataFrame  # standard-log rows to fit on
    users: np.ndarray      # (n_users,) user ids, sorted
    truth: sp.csr_matrix   # (n_users, n_items) positives, rows aligned with users
    seen: sp.csr_matrix    # (n_users, n_items) history views, rows aligned with users


def _user_item_matrix(user_ids: np.ndarray, item_ids: np.ndarray, users: np.ndarray, n_items: int) -> sp.csr_matrix:
    """Boolean matrix with rows aligned to `users` (sorted); pairs for other users are dropped."""
    if len(users) == 0:
        return sp.csr_matrix((0, n_items), dtype=bool)
    row = np.searchsorted(users, user_ids)
    keep = (row < len(users)) & (users[np.minimum(row, len(users) - 1)] == user_ids)
    m = sp.csr_matrix(
        (np.ones(keep.sum(), dtype=bool), (row[keep], item_ids[keep])),
        shape=(len(users), n_items),
    )
    m.sum_duplicates()
    return m


def build_task(log: str, split: str, standard: pd.DataFrame, random: pd.DataFrame, n_items: int) -> EvalTask:
    history = standard[standard["split"].isin(HISTORY_SPLITS[split])]
    target = {"standard": standard, "random": random}[log]
    pos = target[(target["split"] == split) & (target["label"] == 1)]
    users = np.unique(pos["user_id"].to_numpy())
    return EvalTask(
        log=log,
        split=split,
        n_items=n_items,
        history=history,
        users=users,
        truth=_user_item_matrix(pos["user_id"].to_numpy(), pos["video_id"].to_numpy(), users, n_items),
        seen=_user_item_matrix(history["user_id"].to_numpy(), history["video_id"].to_numpy(), users, n_items),
    )


def load_tasks(logs=LOGS, splits=EVAL_SPLITS) -> list[EvalTask]:
    standard = load_processed("log_standard")
    random = load_processed("log_random")
    n_items = len(load_processed("videos_basic"))  # video ids are dense: 0..n_items-1
    return [build_task(log, split, standard, random, n_items) for split in splits for log in logs]


def rank(task: EvalTask, score: Scorer, k: int = max(KS), batch_size: int = 2048) -> np.ndarray:
    """Top-k item ids per task user, best first, with seen items masked out."""
    out = np.empty((len(task.users), k), dtype=np.int64)
    for start in range(0, len(task.users), batch_size):
        stop = min(start + batch_size, len(task.users))
        scores = np.array(score(task.users[start:stop]), dtype=np.float32)  # copy: masked in place
        if scores.shape != (stop - start, task.n_items):
            raise ValueError(f"scorer returned {scores.shape}, want {(stop - start, task.n_items)}")
        seen = task.seen[start:stop].tocoo()
        scores[seen.row, seen.col] = -np.inf
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        out[start:stop] = np.take_along_axis(top, order, axis=1)
    return out


def evaluate(model: str, task: EvalTask, score: Scorer, ks: list[int] = KS) -> pd.DataFrame:
    """Recall@k for one model on one task, as rows in the results-file format."""
    t0 = time.perf_counter()
    per_user = recall_at_k(rank(task, score, k=max(ks)), task.truth, ks)
    print(f"{model} {task.log}/{task.split}: {len(task.users)} users in {time.perf_counter() - t0:.1f}s")
    return pd.DataFrame([
        {"model": model, "log": task.log, "split": task.split, "k": k,
         "recall": round(float(r.mean()), 5), "n_users": len(task.users)}
        for k, r in per_user.items()
    ], columns=RESULT_COLUMNS)


def save_results(rows: pd.DataFrame, path=RESULTS_FILE) -> None:
    """Upsert into the results CSV: re-running a model replaces its old rows for the same log/split."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        key = ["model", "log", "split"]
        stale = old.set_index(key).index.isin(rows.set_index(key).index)
        rows = pd.concat([old[~stale], rows], ignore_index=True)
    rows.sort_values(["model", "log", "split", "k"]).to_csv(path, index=False)
