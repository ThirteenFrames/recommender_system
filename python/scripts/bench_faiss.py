"""Phase 1: FAISS benchmark, exact (flat) vs HNSW maximum-inner-product search over the MF embeddings.

1. Index recall vs single-query latency: on the real catalog and on synthetic catalogs up to
   1M items, for k = 100 and k = 1000 (the retrieval stage's output size). One search thread,
   one query at a time, as in serving. Index recall = overlap with the exact top k.
   Each configuration is timed in ROUNDS rounds, in shuffled order, and the median p50/p99
   across rounds is reported, so CPU clock changes during the run don't bend the curves.
2. Model recall through each index on the real catalog: fetch k + OVERFETCH, drop seen
   videos, keep k, score against test positives, the way Go serving will have to do it.
   Known users only (cold users never reach the index; they fall back to popularity).

Needs artifacts/mf/ from scripts/train_mf.py.
Run from python/:  uv run python scripts/bench_faiss.py    then  scripts/plot_faiss.py
"""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np
import pandas as pd

from recsys.ann import (build_index, filter_seen, index_recall, prepare_queries, search_timed, set_ef_search,
                        synthetic_items)
from recsys.config import ARTIFACTS_DIR, RESULTS_DIR
from recsys.evaluation import load_tasks
from recsys.metrics import recall_at_k

KS = [100, 1000]
EF_SEARCH = [16, 32, 64, 128, 256, 512, 1024, 2048]
SYNTHETIC_SIZES = [30_000, 100_000, 300_000, 1_000_000]
N_QUERIES = 1000
ROUNDS = 3
OVERFETCH = 200  # covers the seen list of ~99% of test users
MODEL_KS = [100, 500, 1000]
BUILD_THREADS = faiss.omp_get_max_threads()

MF_DIR = ARTIFACTS_DIR / "mf"
BENCH_FILE = RESULTS_DIR / "phase1_faiss.csv"
MODEL_FILE = RESULTS_DIR / "phase1_faiss_model_recall.csv"


def bench_catalog(catalog: str, items: np.ndarray, queries: np.ndarray) -> list[dict]:
    faiss.omp_set_num_threads(BUILD_THREADS)
    indexes, build_s = {}, {}
    for kind in ("exact", "hnsw"):
        t0 = time.perf_counter()
        indexes[kind] = build_index(kind, items)
        build_s[kind] = time.perf_counter() - t0
    faiss.omp_set_num_threads(1)

    # (kind, ef, k) for every configuration; ef < k behaves like ef = k, so dedupe on max(ef, k).
    configs = [("exact", None, k) for k in KS]
    configs += [("hnsw", ef, k) for k in KS for ef in sorted({max(ef, k) for ef in EF_SEARCH})]
    truth = {k: indexes["exact"].search(queries, k)[1] for k in KS}
    recall, lat = {}, {c: [] for c in configs}
    for r in range(ROUNDS):
        random.Random(r).shuffle(configs)
        for kind, ef, k in configs:
            if ef is not None:
                set_ef_search(indexes[kind], ef)
            ids, l = search_timed(indexes[kind], prepare_queries(kind, queries), k)
            recall[(kind, ef, k)] = index_recall(ids, truth[k])
            lat[(kind, ef, k)].append((np.percentile(l, 50), np.percentile(l, 99)))

    rows = []
    for (kind, ef, k), per_round in lat.items():
        p50s, p99s = zip(*per_round)
        rows.append({"catalog": catalog, "n_items": len(items), "index": kind, "ef_search": ef, "k": k,
                     "index_recall": recall[(kind, ef, k)], "p50_us": np.median(p50s), "p99_us": np.median(p99s),
                     "build_s": build_s[kind]})
    rows.sort(key=lambda r: (r["k"], r["index"], r["ef_search"] or 0))
    for k in KS:
        e = next(r for r in rows if r["k"] == k and r["index"] == "exact")
        ok = [r for r in rows if r["k"] == k and r["index"] == "hnsw" and r["index_recall"] >= 0.95]
        h = min(ok, key=lambda r: r["p99_us"]) if ok else None
        print(f"{catalog} n={len(items):>9,} k={k:>4}: exact p99 {e['p99_us']:7.0f}us | " +
              (f"hnsw@0.95 ef={h['ef_search']} recall {h['index_recall']:.3f} p99 {h['p99_us']:6.0f}us"
               if h else "hnsw never reaches 0.95") + f" (build {build_s['hnsw']:.1f}s)", flush=True)
    return rows


def model_recall(user_emb: np.ndarray, item_emb: np.ndarray, known: np.ndarray) -> list[dict]:
    faiss.omp_set_num_threads(BUILD_THREADS)
    fetch = max(MODEL_KS) + OVERFETCH
    indexes = {kind: build_index(kind, item_emb) for kind in ("exact", "hnsw")}
    configs = [("exact", None)] + [("hnsw", ef) for ef in sorted({max(ef, fetch) for ef in EF_SEARCH})]
    rows = []
    for task in load_tasks(splits=("test",)):
        mask = np.isin(task.users, known)
        truth, seen = task.truth[mask], task.seen[mask]
        for kind, ef in configs:
            if ef is not None:
                set_ef_search(indexes[kind], ef)
            _, ids = indexes[kind].search(prepare_queries(kind, user_emb[task.users[mask]]), fetch)
            topk = filter_seen(ids, seen, max(MODEL_KS))
            for k, r in recall_at_k(topk, truth, MODEL_KS).items():
                rows.append({"log": task.log, "split": task.split, "index": kind, "ef_search": ef, "k": k,
                             "recall": round(float(r.mean()), 5), "n_users": int(mask.sum())})
        print(f"model recall {task.log}/test ({mask.sum()} known users) done", flush=True)
    return rows


def main() -> None:
    user_emb = np.load(MF_DIR / "user_emb.npy")
    item_emb = np.load(MF_DIR / "item_emb.npy")
    known = np.load(MF_DIR / "known_users.npy")
    rng = np.random.default_rng(0)
    queries = user_emb[rng.choice(known, size=N_QUERIES, replace=False)]

    rows = bench_catalog("real", item_emb, queries)
    for n in SYNTHETIC_SIZES:
        rows += bench_catalog("synthetic", synthetic_items(item_emb, n), queries)
    bench = pd.DataFrame(rows).round({"index_recall": 4, "p50_us": 1, "p99_us": 1, "build_s": 2})
    bench.to_csv(BENCH_FILE, index=False)

    model = pd.DataFrame(model_recall(user_emb, item_emb, known))
    model.to_csv(MODEL_FILE, index=False)
    config = model["index"] + model["ef_search"].map(lambda ef: "" if pd.isna(ef) else f" ef={int(ef)}")
    print(model.assign(config=config).pivot_table(index=["log", "config"], columns="k", values="recall")
          .to_string(float_format="{:.4f}".format))
    print(f"wrote {BENCH_FILE} and {MODEL_FILE}")


if __name__ == "__main__":
    main()
