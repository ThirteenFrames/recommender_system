"""Non-personalized baselines. Each fit_* takes a history frame and returns a Scorer."""

import numpy as np
import pandas as pd

from .evaluation import Scorer


def popularity_counts(history: pd.DataFrame, n_items: int, window_days: int | None = None) -> np.ndarray:
    """Positives per video over the history, or over its last `window_days` calendar days."""
    if window_days is not None:
        dates = pd.to_datetime(history["date"].astype(str), format="%Y%m%d")
        history = history[dates > dates.max() - pd.Timedelta(days=window_days)]
    pos = history.loc[history["label"] == 1, "video_id"].to_numpy()
    return np.bincount(pos, minlength=n_items).astype(np.float32)


def fit_popularity(history: pd.DataFrame, n_items: int, window_days: int | None = None) -> Scorer:
    """Every user gets the same scores; per-user lists differ only by masking seen videos."""
    counts = popularity_counts(history, n_items, window_days)
    return lambda users: np.broadcast_to(counts, (len(users), n_items))


def fit_random(n_items: int, seed: int = 0) -> Scorer:
    """Sanity check: recall@k should come out near k / (unseen catalog size)."""
    rng = np.random.default_rng(seed)
    return lambda users: rng.random((len(users), n_items), dtype=np.float32)
