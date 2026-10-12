"""Retrieval metrics on ranked lists. No knowledge of data splits; see evaluation.py for that."""

import numpy as np
import scipy.sparse as sp


def recall_at_k(topk: np.ndarray, truth: sp.csr_matrix, ks: list[int]) -> dict[int, np.ndarray]:
    """Per-user recall@k for each k.

    topk:  (n_users, K) item ids, best first, with K >= max(ks). Negative ids are padding
           (fewer than K candidates) and count as misses.
    truth: (n_users, n_items) boolean matrix; row i holds user i's positive items.
           Every row must have at least one positive.

    recall@k = |top k ∩ positives| / |positives|. Not normalized by min(k, |positives|):
    users have a median of 2-3 positives, so the difference only shows at tiny k.
    """
    if topk.shape[0] != truth.shape[0]:
        raise ValueError(f"topk has {topk.shape[0]} rows, truth has {truth.shape[0]}")
    if topk.shape[1] < max(ks):
        raise ValueError(f"topk has {topk.shape[1]} columns, need {max(ks)}")
    n_pos = np.asarray(truth.sum(axis=1)).ravel()
    if (n_pos == 0).any():
        raise ValueError("every user needs at least one positive")

    rows = np.repeat(np.arange(topk.shape[0]), topk.shape[1])
    valid = topk >= 0
    hits = np.asarray(truth[rows, np.where(valid, topk, 0).ravel()]).reshape(topk.shape) & valid
    cum_hits = np.cumsum(hits, axis=1)
    return {k: cum_hits[:, k - 1] / n_pos for k in ks}
