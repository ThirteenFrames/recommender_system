import numpy as np
import scipy.sparse as sp

from recsys.ann import (build_index, filter_seen, index_recall, mips_items, mips_queries, prepare_queries,
                        search_timed, set_ef_search, synthetic_items)
from recsys.metrics import recall_at_k


def test_mips_transform_turns_max_inner_product_into_nearest_neighbour():
    rng = np.random.default_rng(3)
    items = rng.standard_normal((300, 8)).astype(np.float32) * rng.uniform(0.2, 3, (300, 1)).astype(np.float32)
    queries = rng.standard_normal((40, 8)).astype(np.float32)
    xi, xq = mips_items(items), mips_queries(queries)
    l2 = ((xq[:, None, :] - xi[None, :, :]) ** 2).sum(-1)
    np.testing.assert_array_equal(l2.argmin(1), (queries @ items.T).argmax(1))


def test_exact_index_matches_brute_force_inner_product():
    rng = np.random.default_rng(0)
    items, queries = rng.standard_normal((500, 16)).astype(np.float32), rng.standard_normal((20, 16)).astype(np.float32)
    ids, lat = search_timed(build_index("exact", items), queries, k=10, warmup=2)
    expected = np.argsort(-(queries @ items.T), axis=1)[:, :10]
    np.testing.assert_array_equal(ids, expected)
    assert (lat > 0).all()


def test_hnsw_with_large_ef_is_near_exact():
    rng = np.random.default_rng(1)
    items, queries = rng.standard_normal((2000, 16)).astype(np.float32), rng.standard_normal((50, 16)).astype(np.float32)
    exact, _ = search_timed(build_index("exact", items), queries, k=10, warmup=0)
    hnsw = build_index("hnsw", items)
    set_ef_search(hnsw, 256)
    approx, _ = search_timed(hnsw, prepare_queries("hnsw", queries), k=10, warmup=0)
    assert index_recall(approx, exact) > 0.9


def test_index_recall_counts_overlap():
    exact = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    approx = np.array([[4, 3, 9, 1], [9, 10, 11, 5]])
    assert index_recall(approx, exact) == (3 / 4 + 1 / 4) / 2


def test_filter_seen_drops_seen_and_pads():
    ids = np.array([[3, 1, 4, -1], [2, 0, 1, 3]])
    seen = sp.csr_matrix(np.array([[0, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=bool))
    assert filter_seen(ids, seen, k=3).tolist() == [[3, 4, -1], [-1, -1, -1]]


def test_recall_treats_padding_as_miss():
    truth = sp.csr_matrix(np.array([[1, 0, 1]], dtype=bool))  # positives: items 0 and 2
    r = recall_at_k(np.array([[2, -1, -1]]), truth, ks=[3])
    np.testing.assert_allclose(r[3], [0.5])


def test_synthetic_items_shape_and_spread():
    rng = np.random.default_rng(2)
    items = rng.standard_normal((100, 8)).astype(np.float32)
    syn = synthetic_items(items, 5000)
    assert syn.shape == (5000, 8) and syn.dtype == np.float32
    np.testing.assert_allclose(syn.std(axis=0), items.std(axis=0) * np.sqrt(1 + 0.25**2), rtol=0.15)
