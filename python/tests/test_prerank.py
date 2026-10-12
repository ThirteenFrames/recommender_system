import numpy as np

from recsys.prerank import prerank


def test_weight_zero_keeps_dot_order_and_popularity_can_promote():
    item_emb = np.array([[1.0], [0.9], [0.1]])
    user = np.array([[1.0]])
    pop = np.array([0.0, 0.0, 1000.0])
    cands = np.array([[0, 1, 2]])
    assert prerank(cands, user, item_emb, pop, weight=0, k=2).tolist() == [[0, 1]]
    assert prerank(cands, user, item_emb, pop, weight=1, k=2).tolist() == [[2, 0]]


def test_padding_stays_last():
    item_emb = np.array([[1.0], [2.0]])
    out = prerank(np.array([[-1, 0, 1]]), np.array([[1.0]]), item_emb, np.zeros(2), weight=0, k=3)
    assert out.tolist() == [[1, 0, -1]]
