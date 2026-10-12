import numpy as np
import pandas as pd

from recsys.mf import MFConfig, mf_scorer, positive_pairs, train_bpr


def test_positive_pairs_are_distinct_positives():
    h = pd.DataFrame({"user_id": [0, 0, 0, 1], "video_id": [1, 1, 2, 3], "label": [1, 1, 0, 1]})
    u, i = positive_pairs(h)
    assert sorted(zip(u.tolist(), i.tolist())) == [(0, 1), (1, 3)]


def test_bpr_learns_two_clusters():
    # Users 0-9 like items 0-4, users 10-19 like items 5-9; nothing else.
    users = np.repeat(np.arange(20), 5)
    items = np.concatenate([np.tile(np.arange(5), 10), np.tile(np.arange(5, 10), 10)])
    losses = []
    model = train_bpr(users, items, n_users=20, n_items=10,
                      cfg=MFConfig(dim=8, epochs=60, lr=0.05, batch_size=32),
                      on_epoch=lambda e, m, loss: losses.append(loss))
    assert losses[-1] < losses[0]
    u, v = model.embeddings()
    scores = u @ v.T
    assert (scores[:10, :5].mean(1) > scores[:10, 5:].mean(1)).all()
    assert (scores[10:, 5:].mean(1) > scores[10:, :5].mean(1)).all()


def test_scorer_uses_fallback_for_cold_users():
    u = np.ones((3, 2), dtype=np.float32)
    v = np.array([[1, 0], [0, 2]], dtype=np.float32)
    fallback = lambda users: np.broadcast_to(np.array([9, 8], dtype=np.float32), (len(users), 2))
    s = mf_scorer(u, v, known_users=np.array([0, 2]), fallback=fallback)(np.array([0, 1, 2]))
    np.testing.assert_array_equal(s, [[1, 2], [9, 8], [1, 2]])
