"""Maximum-inner-product search over MF embeddings with FAISS: exact (flat) and HNSW.

HNSW does not search by raw inner product: inner product is not a metric, and the graph's
recall collapses on it (0.85 vs 0.99 at ef=512 on 300k items in our tests). Instead items
get one extra coordinate sqrt(max_norm^2 - |x|^2) and queries a 0, which makes the L2
nearest neighbour the inner-product maximum (Bachrach et al., 2014). Go serving's HNSW
will need the same transform.
"""

import time

import faiss
import numpy as np
import scipy.sparse as sp

HNSW_M = 32                 # graph degree
HNSW_EF_CONSTRUCTION = 200  # build-time beam width


def mips_items(item_emb: np.ndarray) -> np.ndarray:
    norms = (item_emb.astype(np.float64) ** 2).sum(axis=1)
    extra = np.sqrt(norms.max() - norms)
    return np.hstack([item_emb, extra[:, None]]).astype(np.float32)


def mips_queries(queries: np.ndarray) -> np.ndarray:
    return np.hstack([queries, np.zeros((len(queries), 1), dtype=queries.dtype)]).astype(np.float32)


def build_index(kind: str, item_emb: np.ndarray, m: int = HNSW_M, ef_construction: int = HNSW_EF_CONSTRUCTION) -> faiss.Index:
    """Search the returned index with prepare_queries(kind, user_emb)."""
    item_emb = np.ascontiguousarray(item_emb, dtype=np.float32)
    if kind == "exact":
        index = faiss.IndexFlatIP(item_emb.shape[1])
    elif kind == "hnsw":
        item_emb = mips_items(item_emb)
        index = faiss.IndexHNSWFlat(item_emb.shape[1], m)  # L2
        index.hnsw.efConstruction = ef_construction
    else:
        raise ValueError(f"unknown index kind {kind!r}")
    index.add(item_emb)
    return index


def prepare_queries(kind: str, queries: np.ndarray) -> np.ndarray:
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    return mips_queries(queries) if kind == "hnsw" else queries


def set_ef_search(index: faiss.Index, ef: int) -> None:
    """HNSW search beam width. FAISS uses max(ef, k) internally, so ef < k behaves like ef = k."""
    index.hnsw.efSearch = ef


def search_timed(index: faiss.Index, queries: np.ndarray, k: int, warmup: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Search one query at a time, as serving does. Returns (ids (n, k), latencies in microseconds (n,))."""
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    for q in queries[:warmup]:
        index.search(q[None], k)
    ids = np.empty((len(queries), k), dtype=np.int64)
    lat = np.empty(len(queries))
    for n, q in enumerate(queries):
        t0 = time.perf_counter_ns()
        _, ids[n] = index.search(q[None], k)
        lat[n] = (time.perf_counter_ns() - t0) / 1e3
    return ids, lat


def index_recall(approx: np.ndarray, exact: np.ndarray) -> float:
    """Mean fraction of each exact top-k list that the approximate search also returned."""
    k = exact.shape[1]
    return float(np.mean([len(np.intersect1d(a, e, assume_unique=True)) / k for a, e in zip(approx, exact)]))


def filter_seen(ids: np.ndarray, seen: sp.csr_matrix, k: int) -> np.ndarray:
    """Drop each row's seen items (and FAISS's -1 padding), keep the first k, pad with -1."""
    out = np.full((len(ids), k), -1, dtype=np.int64)
    for n, row in enumerate(ids):
        seen_items = seen.indices[seen.indptr[n]:seen.indptr[n + 1]]
        keep = row[(row >= 0) & ~np.isin(row, seen_items)][:k]
        out[n, :len(keep)] = keep
    return out


def synthetic_items(item_emb: np.ndarray, n: int, noise: float = 0.25, seed: int = 0) -> np.ndarray:
    """Scale the catalog up: each new item is a random real item plus Gaussian noise of
    `noise` x the per-dimension std. Keeps the real clusters and spread of norms, which
    is what HNSW recall is sensitive to."""
    rng = np.random.default_rng(seed)
    base = item_emb[rng.integers(len(item_emb), size=n)]
    jitter = rng.standard_normal(base.shape).astype(np.float32) * (noise * item_emb.std(axis=0))
    return (base + jitter).astype(np.float32)
