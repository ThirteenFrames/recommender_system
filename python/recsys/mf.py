"""Matrix factorization for retrieval: BPR loss on positives, uniform catalog negatives.

Scores are a plain dot product (no biases), so the embeddings drop straight into FAISS
inner-product indexes and the Go exact-search loop.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .evaluation import Scorer


@dataclass(frozen=True)
class MFConfig:
    dim: int = 64
    epochs: int = 20
    lr: float = 0.005
    l2: float = 1e-5
    batch_size: int = 4096
    seed: int = 0


class MF(torch.nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int):
        super().__init__()
        self.user = torch.nn.Embedding(n_users, dim)
        self.item = torch.nn.Embedding(n_items, dim)
        torch.nn.init.normal_(self.user.weight, std=0.1)
        torch.nn.init.normal_(self.item.weight, std=0.1)

    def embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        return self.user.weight.detach().numpy().copy(), self.item.weight.detach().numpy().copy()


def positive_pairs(history: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distinct (user, video) pairs with a positive label in the history."""
    pos = history.loc[history["label"] == 1, ["user_id", "video_id"]].drop_duplicates()
    return pos["user_id"].to_numpy(), pos["video_id"].to_numpy()


def train_bpr(
    users: np.ndarray,
    items: np.ndarray,
    n_users: int,
    n_items: int,
    cfg: MFConfig,
    on_epoch: Callable[[int, MF, float], None] | None = None,
) -> MF:
    """Train with BPR. on_epoch(epoch, model, mean_loss) is called after each epoch (1-based)."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = MF(n_users, n_items, cfg.dim)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    u_all, i_all = torch.tensor(users, dtype=torch.long), torch.tensor(items, dtype=torch.long)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(u_all), generator=gen)
        total = 0.0
        for start in range(0, len(perm), cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            u, i = model.user(u_all[idx]), model.item(i_all[idx])
            j = model.item(torch.randint(n_items, (len(idx),), generator=gen))
            diff = (u * i).sum(1) - (u * j).sum(1)
            reg = (u.pow(2) + i.pow(2) + j.pow(2)).sum(1).mean()
            loss = -F.logsigmoid(diff).mean() + cfg.l2 * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if on_epoch is not None:
            model.eval()
            on_epoch(epoch, model, total / len(perm))
    return model


def mf_scorer(user_emb: np.ndarray, item_emb: np.ndarray, known_users: np.ndarray, fallback: Scorer) -> Scorer:
    """Dot-product scores; users with no history positives (no learned embedding) use `fallback`."""
    known = np.zeros(len(user_emb), dtype=bool)
    known[known_users] = True

    def score(users: np.ndarray) -> np.ndarray:
        scores = user_emb[users] @ item_emb.T
        cold = ~known[users]
        if cold.any():
            scores[cold] = fallback(users[cold])
        return scores

    return score
