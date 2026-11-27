# Real-Time Recommender System

A small version of the system behind a short-video feed, built on real Kuaishou logs (KuaiRand-Pure). It has two halves:

- **A serving funnel in Go.** It turns one request into a ranked feed in about 2.5 ms p99: retrieval, then pre-rank, then a LightGBM ranker, then diversity re-ranking, all within a latency budget.
- **A streaming feature pipeline in Go.** It keeps user and item features fresh within milliseconds of user activity. Redis Streams stands in for Kafka, and a hand-written consumer stands in for Flink.

The focus is infrastructure rather than model accuracy. The models are simple on purpose. The work went into serving them correctly, quickly and observably, and into making training and serving compute the same features.

The full plan and milestones are in [`docs/PLAN.md`](docs/PLAN.md).

## Contents

- [Architecture](#architecture)
- [Status](#status)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Mapping to Kafka and Flink](#mapping-to-kafka-and-flink)
- [How to run](#how-to-run)
- [Repository layout](#repository-layout)
- [Future work](#future-work)

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline (Python)"]
        logs[(KuaiRand logs)] --> prep[prepare_data]
        prep --> mf[MF / BPR<br/>embeddings]
        prep --> replayfile[(replay.csv)]
        feats[(features.csv)] --> lgb[LightGBM<br/>ranker]
    end

    subgraph stream["Streaming (Go + Redis)"]
        replayfile --> sim[simulator]
        sim -->|impressions, actions| rs[(Redis Streams)]
        rs --> cons[consumer<br/>consumer group,<br/>checkpoints]
        cons -->|raw feature state,<br/>seen sets| store[(Redis<br/>feature store)]
    end

    replayfile --> fr[featurereplay<br/>same Go feature code]
    fr --> feats

    subgraph serve["Serving (Go)"]
        req([GET /recommend]) --> f[features]
        f --> r1[retrieve 1000<br/>exact or HNSW]
        r1 --> r2[pre-rank to 100<br/>dot + w·log popularity]
        r2 --> r3[rank<br/>LightGBM evaluator]
        r3 --> r4[re-rank<br/>author and tag caps]
        r4 --> resp([feed])
    end

    store --> f
    mf -->|embeddings, files| r1
    lgb -->|JSON model dump| r3
```

**Language split.** Go runs everything online and latency-sensitive: the simulator, the consumer, the server and the load generator. Python runs everything offline: data prep, training, the FAISS benchmark and the plots. The two sides communicate only through files. Python exports embeddings as raw float32 plus a manifest with sha256 hashes and parity checks, and exports the LightGBM model as a JSON dump. Go verifies and loads them at startup.

**The funnel.**

| Stage | What it does |
|---|---|
| Features | Reads the user's raw feature state and seen set from Redis, with a 5 ms timeout. Item features come from an in-process cache refreshed every second. |
| Retrieve | Finds the top 1000 unseen items by dot product against MF embeddings, with exact search or HNSW. Users without an embedding get popular items. |
| Pre-rank | Cuts to 100 with `dot + 0.75 · log1p(popularity)`. The weight was tuned on the validation days. |
| Rank | Scores with LightGBM on 13 real-time features, through a Go evaluator of the model's JSON dump. |
| Re-rank | Allows at most 2 videos per author, and at most 2 of one primary tag in any 5 consecutive positions. |

The budget (50 ms by default) is checked between stages. When time runs short, optional stages are skipped and the response says which ones. If the feature store is slow or down, the request still succeeds without features.

## Status

| Phase | Status |
|---|---|
| 0. Data, label, time split, event schemas | Done |
| 1. Offline baselines: popularity, MF, FAISS benchmark, LightGBM ranker | Done |
| 2. Serving funnel in Go, with load tests | Done, except a freshness boost in re-rank (the data has no freshness signal yet) |
| 3. Real-time features: simulator, consumer, checkpoints, parity | Done |
| 4. Closed feedback loop | Skipped by design: KuaiRand can't say how users react to videos they never saw |
| 5. Fault injection: late data, index staleness, overload | Not started (crash recovery is already tested, see below) |
| 6. Write-up | This README |
| Extension: online joiner | Not started |

## Results

All latency numbers were measured on one Windows laptop, with the server, the load generator and Redis (in Docker) sharing the same cores. Absolute numbers are therefore pessimistic. Only runs made back to back in one session are compared with each other.

### Data and evaluation

- **Dataset.** KuaiRand-Pure: 2.6M cleaned views of 7,583 videos by 27,285 users, from 2022-04-08 to 05-08. It includes a random-exposure log, where the app showed randomly chosen videos.
- **Label.** A view is positive if `is_like == 1` or `long_view == 1`. It's defined once in Python and once in Go, and the two agree on 100% of rows. "Any action arrived" is never the label, because nearly every view has a play-time event.
- **Split by time.** Train on 04-08 to 04-21, validate on 04-22 to 04-28, test on 04-29 to 05-08.
- **Two test sets.** The standard log is shaped by Kuaishou's own recommender. The random-exposure log is not, which makes it a fairer test. Nothing is trained on it.

### Retrieval quality (test recall@1000)

| Model | Standard log | Random log |
|---|---|---|
| Random | 0.131 | 0.133 |
| Popularity, last 3 days | 0.705 | 0.226 |
| MF with BPR loss, dim 32 | **0.800** | **0.260** |

The pre-rank formula raises test recall@100 from 0.315 (dot product only) to 0.364.

### Retrieval speed: exact search against HNSW

![FAISS recall against latency](results/phase1_faiss_recall_latency.png)

- **FAISS (Python).** HNSW is about 10× faster than exact search at 1M items for k=100 (846 µs against 8.3 ms p99). At k=1000, exact search stays faster up to about 200k items.
- **Same comparison in Go** (`fogfish/hnsw`, with an inner-product-to-L2 transform). On the real 7.6k catalog, the two tie at k=100, and exact search wins at k=1000 (559 µs against 845 µs p99). At 100k items, HNSW is 2.4× faster at k=100.
- **Model recall.** HNSW lost no measurable model recall on the real catalog.
- **Conclusion.** For this catalog, exact search is the right default. HNSW only pays off at catalogs 10 to 100 times larger.

![Go retrieval recall against latency](results/phase2_retrieval_recall_latency.png)

### Ranker: choosing the model size

| Model | Test AUC (standard) | Test AUC (random) |
|---|---|---|
| Best single feature (`item_long_view_rate_24h`) | 0.625 | 0.614 |
| LightGBM, 510 trees (best on validation) | 0.642 | 0.669 |
| LightGBM, 100 trees (exported) | 0.641 | 0.669 |

The exported size was set by a rule fixed before looking at the curve: the smallest model within 0.001 of the best validation AUC, which is about the AUC's noise. That keeps all the accuracy and makes ranking 4× cheaper.

![Ranker accuracy against cost](results/phase2_ranker_tradeoff.png)

### End-to-end serving latency

Full funnel with real-time features and the 100-tree ranker, at 2,000 req/s for 15 s:

| Stage | p50 | p99 |
|---|---|---|
| Features (Redis) | 0.29 ms | 1.39 ms |
| Retrieve (exact, 1000) | 0.38 ms | 0.63 ms |
| Pre-rank | 0.13 ms | 0.21 ms |
| Rank (100 trees × 100 candidates) | 0.41 ms | 0.74 ms |
| Re-rank | 0.006 ms | 0.013 ms |
| **Total, server side** | **1.22 ms** | **2.47 ms** |

No request failed or went over budget. Changing the model size in the same session:

| Trees | Rank p50 | Total p99 |
|---|---|---|
| 40 | 0.15 ms | 1.9 ms |
| 100 | 0.41 ms | 2.5 ms |
| 510 | 1.8 ms | 5.7 ms |

![Serving latency](results/phase3_serving_latency.png)

Without the feature store, the funnel served 6,000 req/s at 1.2 ms p99 with exact retrieval. With the feature store, the capacity limit on this laptop is somewhere between 2,000 and 3,000 req/s.

### Feature freshness

This is the lag from an event entering the stream to its features being readable by the server, with one consumer:

| Event rate | p50 | p99 |
|---|---|---|
| 15k events/s | 2.0 ms | 32 ms |
| 30k events/s | 1.7 ms | 61 ms |
| 60k events/s | 4.6 ms | 109 ms |
| 120k events/s | 88 ms | 487 ms (saturated) |

![Feature freshness](results/phase3_freshness.png)

## Design decisions

### Training/serving parity by construction

Models fail silently when training features are computed differently from serving features. For example, a window might include its boundary in one implementation and exclude it in the other, or a zero-view rate might be `NaN` in pandas and 0 in Go.

Here the feature logic exists once, in pure Go (`go/internal/features`). It has no Redis, no wall clock and no knowledge of who calls it:

- **Online:** `cmd/consumer` applies events from Redis Streams to the feature state.
- **Offline:** `cmd/featurereplay` applies the same events, in the same order, from the replay file. At each impression it writes the features as of that moment, which gives the ranker's training set.

The 13-slot model input is also built by one function (`go/internal/ranking/vector.go`), used by both paths. Python never computes a feature.

`featurereplay -verify` checks this end to end. It evaluates every key the server reads, the same way the server does, and compares it with the offline replay. It passed, including after a hard kill and restart of the consumer.

### Raw state in the store, evaluated at read time

The consumer writes raw state to Redis (minute buckets, recent items, decayed tag scores) plus a watermark. It does not write finished feature values.

The server evaluates windows at request time with the same functions the offline replay uses. If the consumer wrote "views in the last 5 minutes" directly, the value would go stale for any user who stopped acting, because nothing would rewrite the key.

### Restart-safe stream processing

The consumer only acknowledges messages inside its checkpoint, which is one Redis `MULTI` transaction holding the state, the last stream ID and the `XACK`s. Either all three are written or none are.

After a crash, the consumer restores the checkpoint and re-applies exactly the messages it hadn't acknowledged. Feature writes are keyed `SET`s of absolute values rather than `INCR`s, so writing a key twice does no harm.

### Simulated reaction delays

Each KuaiRand row stores a view and all its reactions under one timestamp. The simulator emits the impression at time T and the reactions at T + `min(play_time, 30 s)`. The delays are therefore simulated, not observed.

### Other choices

- **Own LightGBM evaluator.** The Go `leaves` library only reads LightGBM's v3 model format, and LightGBM 4.x writes v4. The evaluator for the JSON dump is about 150 lines and matches Python to 1e-16.
- **The MF score is not a ranker feature.** The exported MF model was trained on the validation days too, so using its score would leak labels into the ranker. Adding it properly needs MF and the ranker trained on different periods.
- **High-resolution clock.** Go's `time.Now` only advances about every millisecond on Windows, which hides everything under 1 ms. Timing uses `QueryPerformanceCounter` (`go/internal/clock`).

## Mapping to Kafka and Flink

| Concept | Here | Production equivalent |
|---|---|---|
| Append-only log, offsets | Redis Streams `impressions` and `actions` | Kafka topics |
| Consumer groups, acknowledgements | `XREADGROUP` and `XACK` in `cmd/consumer` | Kafka consumer groups, committed offsets |
| Event-time windows | Minute buckets evaluated at a watermark | Flink event-time windows and watermarks |
| Exactly-once state | Atomic checkpoint (state + offset + acks), idempotent `SET`s | Flink checkpoints, Kafka transactions |
| Point-in-time features | `featurereplay` snapshots each impression | Feature-store point-in-time joins |
| Online feature store | Redis, read with a 5 ms timeout | Redis, Aerospike or an internal key-value store |
| Graceful degradation | Stage skipping within the budget, serving without features | Load shedding, fallback paths |

## How to run

### Prerequisites

- **Go 1.26.** An older local Go downloads it automatically, because `GOTOOLCHAIN=auto` is the default.
- **Python 3.12** with [uv](https://docs.astral.sh/uv/).
- **Docker**, for Redis.
- **KuaiRand-Pure** from [Zenodo record 10439422](https://zenodo.org/records/10439422) (`KuaiRand-Pure.tar.gz`, about 46 MB), extracted to `data/raw/KuaiRand-Pure/`.

Python scripts run from `python/`, and Go commands run from `go/`. Their default paths assume that.

### 1. Offline pipeline

```sh
cd python
uv sync
uv run python scripts/prepare_data.py        # clean, dedupe, label, split -> data/processed/
uv run python scripts/baseline_popularity.py # popularity baselines -> results/phase1_retrieval.csv
uv run python scripts/train_mf.py            # MF embeddings -> artifacts/mf/
uv run python scripts/tune_prerank.py        # pre-rank weight -> artifacts/mf/prerank.json
uv run python scripts/export_artifacts.py    # serving files for Go -> artifacts/serving/
uv run python scripts/export_replay.py       # time-ordered events -> data/processed/replay.csv

cd ../go
go run ./cmd/featurereplay -out ../data/processed/features.csv  # training features, from Go

cd ../python
uv run python scripts/train_ranker.py        # LightGBM -> artifacts/ranker/
uv run python scripts/export_artifacts.py    # run again, to copy the ranker into artifacts/serving/
```

The benchmarks and plots are separate:

```sh
uv run python scripts/bench_faiss.py && uv run python scripts/plot_faiss.py
cd ../go && go run ./cmd/benchretrieval && go run ./cmd/benchranker
```

### 2. Live system

Start Redis and check the connection:

```sh
docker run -d --name redis -p 6379:6379 redis:7
cd go
go run ./cmd/smoke
```

Then run each of these in its own terminal from `go/`. Start the simulator first, because `-reset` deletes the streams, and the consumer's group must be created after that.

```sh
go run ./cmd/simulator -reset -speedup 3600     # replay events at 1 h of event time per second
go run ./cmd/consumer -reset -freshness ../results/raw/freshness.csv
go run ./cmd/server                             # :8080, exact retrieval; add -retriever hnsw to compare
```

Request a feed:

```sh
curl "localhost:8080/recommend?user_id=0&k=10"
```

The response contains the items, a per-stage `timings_us` map, any skipped stages, whether the request went over budget, and the event time of the features it used.

Run a load test:

```sh
go run ./cmd/loadgen -rate 2000 -duration 15s -summary ../results/phase3_serving_latency.csv -label my-run
```

Check parity against the consumer's checkpoint. For a crash test, hard-kill the consumer, restart it without `-reset`, let it catch up, then run:

```sh
go run ./cmd/featurereplay -verify
```

### 3. Tests

```sh
cd python && uv run pytest
cd go && go test ./...
```

## Repository layout

```
go/                     Go module: everything online
  cmd/simulator/        replays the logs into Redis Streams at a chosen speedup
  cmd/consumer/         streaming feature consumer (consumer group, checkpoints, freshness CSV)
  cmd/featurereplay/    offline run of the same feature code: training features and parity check
  cmd/server/           serving funnel: features -> retrieve -> pre-rank -> rank -> re-rank
  cmd/loadgen/          open-loop load generator (per-request CSV and summary row)
  cmd/benchretrieval/   exact search against HNSW: recall and latency
  cmd/benchranker/      ranker cost per model size
  cmd/smoke/            Redis Streams round trip
  internal/features/    pure event-time feature logic, shared by consumer and replay
  internal/featurestore/ server-side Redis reader and in-process item cache
  internal/retrieval/   exact search and HNSW behind one interface
  internal/ranking/     feature vector, LightGBM JSON evaluator
  internal/pipeline/    funnel stages and latency budget
  internal/replay/      replay file to events, in emission order
  internal/events/      event schemas, stream names, the Go label rule
  internal/artifacts/   loads and verifies the exported files
  internal/clock/       high-resolution timer
python/                 everything offline (uv project)
  recsys/               config, labels, data loading, the shared recall@K protocol
  scripts/              data prep, training, export, benchmarks, plots
  tests/                pytest
results/                measured CSVs and plots (per-request CSVs in results/raw/ are not committed)
docs/PLAN.md            project plan and milestones
```

## Future work

**Phase 5: break things on purpose.**
- **Overload.** First re-measure capacity with and without features, back to back. Then push past it and degrade gracefully: shed load, skip the ranker, or fall back to popular items. Refreshing only changed items in the item cache should also cut its cost.
- **Late data.** Inject out-of-order and delayed events, add a lateness allowance to the watermark, and measure how much data gets dropped.
- **Index staleness.** Add new items without rebuilding the HNSW index, and measure how recall decays with incremental adds against periodic rebuilds.

**Online joiner (extension).** Join each impression with the reactions that arrive later, apply the label rule after a wait window, and write labeled examples to a `training-samples` stream. Attach the features serving actually used, so training sees exactly what serving saw. The interesting measurement is label accuracy against wait-window length: a longer window gives more accurate labels, but staler data and more memory.

**Scaling the consumer.** One consumer saturates at about 120k events/s. The next step is partitioning by user ID across several consumers, which is the same thing Kafka partitions do.

**Models.**
- Train MF and the ranker on separate periods, so the MF score can become a ranker feature.
- Replace MF with a two-tower model.
- Add a freshness boost to re-ranking, once there's a freshness signal. Upload dates in this dataset only span three days, so the first time an item appears in the stream is a better candidate.
- Swap Redis Streams for Kafka or Redpanda.
