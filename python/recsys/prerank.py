"""Pre-rank: a cheap rescoring of the retrieved candidates, cutting ~1000 to ~100.

score = dot(user, item) + weight * log1p(popularity count)

Go implements the same formula (go/internal/prerank); keep the two in sync. The weight is
chosen on valid by scripts/tune_prerank.py and exported with the serving artifacts.
"""

import numpy as np

RETRIEVE_K = 1000
PRERANK_K = 100


def prerank_scores(dots: np.ndarray, pop_counts: np.ndarray, weight: float) -> np.ndarray:
    return dots + weight * np.log1p(pop_counts)


def prerank(candidates: np.ndarray, user_vecs: np.ndarray, item_emb: np.ndarray, pop_counts: np.ndarray,
            weight: float, k: int = PRERANK_K) -> np.ndarray:
    """Rescore each row of candidate ids (padding -1 stays last) and keep the best k."""
    valid = candidates >= 0
    safe = np.where(valid, candidates, 0)
    dots = np.einsum("nd,nkd->nk", user_vecs, item_emb[safe])
    scores = np.where(valid, prerank_scores(dots, pop_counts[safe], weight), -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(valid, order, axis=1), np.take_along_axis(candidates, order, axis=1), -1)
