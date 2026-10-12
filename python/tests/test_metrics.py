import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys.evaluation import EvalTask, build_task, evaluate, rank, save_results
from recsys.metrics import recall_at_k


def csr(rows, n_items):
    m = sp.lil_matrix((len(rows), n_items), dtype=bool)
    for i, items in enumerate(rows):
        for j in items:
            m[i, j] = True
    return m.tocsr()


def task_from(users, truth, seen, n_items):
    return EvalTask("standard", "valid", n_items, pd.DataFrame(), np.array(users),
                    csr(truth, n_items), csr(seen, n_items))


def test_recall_at_k_hand_computed():
    topk = np.array([[3, 1, 4, 0], [2, 0, 1, 3]])
    truth = csr([[1, 0], [3]], n_items=5)
    r = recall_at_k(topk, truth, ks=[1, 2, 4])
    np.testing.assert_allclose(r[1], [0.0, 0.0])
    np.testing.assert_allclose(r[2], [0.5, 0.0])
    np.testing.assert_allclose(r[4], [1.0, 1.0])


def test_recall_rejects_users_without_positives():
    with pytest.raises(ValueError):
        recall_at_k(np.array([[0], [1]]), csr([[0], []], n_items=2), ks=[1])


def test_rank_masks_seen_items_and_orders_best_first():
    task = task_from([0, 1], truth=[[0], [1]], seen=[[4], [3]], n_items=5)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    top = rank(task, lambda u: np.tile(scores, (len(u), 1)), k=3, batch_size=1)
    assert top.tolist() == [[3, 2, 1], [4, 2, 1]]


def test_random_scorer_recall_is_k_over_n():
    rng = np.random.default_rng(0)
    n_users, n_items = 2000, 1000
    truth = [rng.choice(np.arange(1, n_items), size=3, replace=False).tolist() for _ in range(n_users)]
    task = task_from(range(n_users), truth=truth, seen=[[0]] * n_users, n_items=n_items)
    rows = evaluate("random", task, lambda u: rng.random((len(u), n_items)), ks=[100, 500])
    for _, row in rows.iterrows():
        assert abs(row["recall"] - row["k"] / (n_items - 1)) < 0.02


def test_build_task_history_users_and_seen():
    std = pd.DataFrame({
        "user_id":  [0, 0, 1, 0, 1, 2, 1],
        "video_id": [1, 2, 3, 4, 2, 0, 4],
        "label":    [1, 0, 1, 1, 1, 0, 1],
        "split":    ["train", "train", "train", "valid", "valid", "valid", "test"],
    })
    rnd = pd.DataFrame({"user_id": [2], "video_id": [3], "label": [1], "split": ["valid"]})

    t = build_task("standard", "valid", std, rnd, n_items=5)
    assert t.users.tolist() == [0, 1]  # user 2 has no positive in valid
    assert t.truth.nonzero()[1].tolist() == [4, 2]
    assert sorted(zip(*t.seen.nonzero())) == [(0, 1), (0, 2), (1, 3)]  # train views, any label

    t = build_task("random", "valid", std, rnd, n_items=5)
    assert t.users.tolist() == [2] and t.seen.nnz == 0  # random log is a target, never history

    t = build_task("standard", "test", std, rnd, n_items=5)
    assert len(t.history) == 6  # test history = train + valid
    assert t.users.tolist() == [1]
    assert sorted(t.seen.nonzero()[1].tolist()) == [2, 3]  # user 1's train and valid views


def test_save_results_replaces_rows_for_same_model(tmp_path):
    path = tmp_path / "r.csv"

    def row(model, recall):
        return pd.DataFrame([{"model": model, "log": "standard", "split": "valid",
                              "k": 10, "recall": recall, "n_users": 1}])

    save_results(row("a", 0.1), path)
    save_results(row("b", 0.2), path)
    save_results(row("a", 0.3), path)
    out = pd.read_csv(path)
    assert sorted(zip(out["model"], out["recall"])) == [("a", 0.3), ("b", 0.2)]
