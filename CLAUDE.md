# CLAUDE.md

This file guides Claude Code when working in this repository.

## What this project is

A learning project that builds a small real-time recommender system for a short-video feed, as preparation for the TikTok Software Engineer Graduate role (Recommendation Architecture, Feeds Infrastructure). The full plan, with phases and milestones, is in `docs/PLAN.md` (the original is `Recommender_Overall_Plan.docx`). Read it before starting a new phase.

**The focus is infrastructure, not model accuracy.** Prefer a simple model served correctly, quickly and observably over a sophisticated one. When in doubt, build the thin end-to-end path first, then thicken each stage.

## Current status

Phase 0 is done except the "Go basics" milestone, which is the user's own Tour of Go practice. Data decisions (label, time split, event formats, dataset quirks) are recorded in `docs/DATA.md`.

Phase 1 is partly done:
- Done: the shared recall@K protocol, the popularity baseline (3-day window), MF with BPR (dim 32; test recall@1000 is 0.800 on the standard log and 0.260 on the random log), and the export of embeddings and popularity to `artifacts/serving/`.
- FAISS benchmark (exact and HNSW, no IVF-PQ by choice), run on 2026-10-11 on AC power at full clock. Outputs are `results/phase1_faiss*`.
  - k=100: HNSW beats exact search from 30k items, and is 10× faster at 1M (846 µs against 8.3 ms p99).
  - k=1000: exact search wins up to about 200k items.
  - On the real catalog, HNSW costs no model recall.
- LightGBM ranker, built on 2026-10-11 after Phase 3 (`scripts/train_ranker.py`, `results/phase2_ranker*`).
  - It is trained on `data/processed/features.csv` from `cmd/featurereplay`. There is no pandas feature code.
  - It has 13 features, defined once in Go in `internal/ranking/vector.go`: user real-time rates, tag affinity, item 15-minute and 24-hour stats, and duration.
  - Early stopping is on valid AUC only, and the best model has 510 trees. An earlier run stopped at 40 because log loss, which LightGBM also tracks by default, stopped improving first.
  - **The exported model has 100 trees**: the smallest size within 0.001 of the best standard/valid AUC (`AUC_TOLERANCE`, about the AUC's noise), a rule fixed before looking at the curve. `--trees N` overrides it.
    - Test AUC is 0.641 on the standard log and 0.669 on the random log, against 0.642/0.669 for 510 trees. The best single feature scores 0.625 and 0.614.
    - Evidence is in `results/phase2_ranker_tradeoff.png`, built from the AUC-vs-trees curve (`phase2_ranker_curve.csv`) and the Go cost per size (`cmd/benchranker`, `phase2_ranker_cost.csv`).
    - On the random log, AUC plateaus at about 150 trees.
  - The MF score is deliberately not a feature: the exported MF saw train and valid, so it would leak labels.

Phase 2 is mostly built. The `cmd/server` funnel is:
1. Retrieve 1000 by exact search, with popularity for cold users.
2. Pre-rank to 100 with dot + 0.75·log1p(popularity). The weight was tuned on valid by `scripts/tune_prerank.py`, and it raises test recall@100 from 0.315 to 0.364.
3. Rank: LightGBM, via an own evaluator of the JSON model dump (`internal/ranking/model.go`). It matches Python to 1e-16.
   - `leaves` was rejected because it only reads the v3 model format, and LightGBM 4.x writes v4.
   - Item features come from an in-process cache (`internal/featurestore/itemcache.go`, refreshed every 1 s). Reading them per request was a 100-key `MGET` that saturated the machine at 1,000 req/s.
4. Re-rank: at most 2 videos per author, and at most 2 of one primary tag in any 5 consecutive positions.

The deadline is checked at stage boundaries, and optional stages are skipped when time runs short. `cmd/loadgen` is an open-loop load generator that writes per-stage CSVs. Timing uses `internal/clock`, because Go's `time.Now` has about 1 ms resolution on Windows.

Measured on 2026-10-11:
- Go retrieval (`cmd/benchretrieval` writes `results/phase2_retrieval*`):
  - Real catalog: exact search and HNSW tie at k=100 (about 180 µs p99), and exact wins at k=1000 (559 µs against 845 µs).
  - 100k items: HNSW is 2.4× faster at k=100.
- Load tests (`cmd/loadgen -summary` writes `results/phase2_latency.csv` and `.png`):
  - With exact search, total server p99 is 0.75–1.2 ms from 200 to 6,000 req/s.
  - With HNSW it is 1.2–3.0 ms, and at 6,000 req/s 20 requests were degraded by the budget logic.
  - The server and the load generator share one machine.
  - Per-request CSVs go to `results/raw/`, which is gitignored.

Still open:
- The freshness boost, which has no signal yet.

Phase 3 is done. Feature definitions, the replay file and the parity checks are documented in `docs/DATA.md`.
- `scripts/export_replay.py` writes `replay.csv`.
- `cmd/simulator` publishes it to Redis Streams at a chosen speedup. `internal/replay` provides the shared event order.
- `cmd/consumer` runs a consumer group and the pure `internal/features` code, writing `feat:user:*`, `feat:item:*` and `seen:*`.
  - Checkpoints are one `MULTI` transaction holding the state blob, the last ID and the `XACK`s.
  - On restart it re-applies its own pending messages. Bug fixed on 2026-10-11: it used to re-read from "0" without advancing, which re-applied the same batch.
- `cmd/featurereplay`:
  - `-out` writes `data/processed/features.csv`, the training features.
  - `-verify` checks parity against the consumer checkpoint. It passed, including after a hard kill and restart.
- The server's first stage reads features and the seen set from Redis. It times out after 5 ms and degrades without failing.
  - It requires `ContextTimeoutEnabled` (otherwise a paused Redis blocked requests for 5 s) and `MinIdleConns`.

Phase 3 measurements (2026-10-11):
- Freshness, from an event entering the stream to its features being readable: p50 is 2–5 ms and p99 30–110 ms up to 60k events/s. At 120k events/s the single consumer saturates (p99 is 487 ms). See `results/phase3_freshness*`.
- Serving with the feature store (`results/phase3_serving_latency*`): total p99 is 6–7 ms up to 2,000 req/s, and the system collapses from 3,000 req/s. Without features, it handled 6,000 req/s at 1.2 ms p99.
  - The cause is CPU saturation on one machine: each request makes a Redis round trip through Docker Desktop's port forwarding, while the server, load generator and Redis VM compete for the same cores.
  - Mitigations belong to Phase 5 overload work: load shedding, a short-TTL in-process cache, or co-locating the server with Redis.
- The feature store holds raw state (buckets, recent items, tag scores) plus `features:watermark`. Readers evaluate with `features.Config.EvalUser`/`EvalItem` at the watermark, so stale keys can't skew serving against training.
  - `featurereplay -verify` also checks every served key, evaluated the way the server does, against the offline replay. It passed.
- Full funnel with the ranker, measured back to back on 2026-10-12 (`ranker-*-trees` rows in `phase3_serving_latency.csv`), at 2,000 req/s:
  - 40 trees: rank 0.15 ms p50, total p99 1.9 ms.
  - 100 trees: rank 0.41 ms p50, total p99 2.5 ms.
  - 510 trees: rank 1.8 ms p50, total p99 5.7 ms.
  - None failed or went over budget. `cmd/server -ranker-model ... -ranker-trees N` serves a truncated model for such tests.
- **Caveat about runs from 2026-10-11 late evening:** the reported collapses were confounded by background load on the machine. Those are the 510 trees at 1,000 req/s, the 2,000 req/s with a 1 s item refresh, and possibly the features-only limit of 2,000–3,000 req/s. Run back to back, they did not reproduce.
  - Compare only runs from one session on this laptop.
  - Re-baseline capacity (with and without features) back to back before starting Phase 5's overload work.
  - At 2,000 req/s it collapses with a 1 s item refresh. With a 5 s refresh there are no failures, but p99 is 108 ms.
  - That rate is near this machine's limit. The fix is in Phase 5, for example refreshing only changed items.

HNSW in Go uses `github.com/fogfish/hnsw` (standard search, Windows-compatible) with the inner-product-to-L2 transform from `internal/retrieval/mips.go`. Select it with `cmd/server -retriever hnsw`. With M=32, recall against exact search is 0.995 at k=100 and 0.998 at k=1000, and the parallel build takes about 2 s. `coder/hnsw` was rejected: its dependency `renameio` doesn't build on Windows, and its search isn't standard HNSW. The fogfish library's random source isn't goroutine-safe, so `NewHNSW` wraps it in a lock.

Update this section as phases are completed, and tick off milestones in `docs/PLAN.md`.

How to run what exists:
- Python: `cd python && uv sync`, then `uv run python scripts/prepare_data.py` (needs `data/raw/KuaiRand-Pure/`) and `uv run pytest`.
- Go: `cd go && go test ./... && go run ./cmd/smoke` (needs Redis). `go.mod` requires Go 1.26 because of go-redis v9.23. An older local Go downloads that toolchain automatically (`GOTOOLCHAIN=auto`).

## Stack and language split

- **Go**: everything online and latency-sensitive — event simulator, feature consumer, serving service, online joiner, load generator.
- **Python**: everything offline — data prep, training (PyTorch matrix factorization, LightGBM ranker), FAISS index benchmark, analysis and plots (pandas, matplotlib).
- **Redis** (single Docker container): Redis Streams as the event log (stands in for Kafka) and Redis as the feature store.
- Python and Go communicate **only through files**: Python exports embeddings (simple binary or JSON) and the LightGBM model (JSON format, `Booster.dump_model()`); Go loads them at startup. Keep it that way.
- Dataset: **KuaiRand-Pure** (Kuaishou short-video logs, including random-exposure logs).

## Layout

Partly created. Follow this unless there is a reason to change it, and update this file if you do.

```
go/                 Go module (single go.mod): github.com/ThirteenFrames/recommender_system/go
  cmd/smoke/        environment check: Redis Streams round trip with the event schema
  internal/artifacts/ loads + verifies artifacts/serving (sha256, shapes, parity checks)
  internal/retrieval/ Retriever interface; Exact (dot-product heap); HNSW (fogfish/hnsw + MIPS->L2 transform); parity tests vs Python
  internal/pipeline/  funnel stages (pre-rank, rank placeholder, re-rank) + latency budget
  internal/clock/     high-resolution clock (QueryPerformanceCounter on Windows)
  internal/replay/    replay.csv -> impression/action events in emission order (simulator + offline replay)
  internal/features/  pure event-time feature state (windows, tag affinity), checkpoint codec, Redis key names
  internal/featurestore/ server-side Redis reader (user state + seen set + watermark) and in-process item cache
  internal/ranking/   ranker feature vector (shared with featurereplay), LightGBM JSON evaluator, Ranker
  cmd/simulator/    replays KuaiRand logs into Redis Streams
  cmd/consumer/     feature consumer (consumer group, checkpoints, freshness CSV)
  cmd/featurereplay/ offline replay through the same feature code: training features + parity verify
  cmd/server/       serving service: retrieve -> pre-rank -> rank -> re-rank
  cmd/joiner/       online joiner (extension)
  cmd/loadgen/      open-loop load generator (per-request CSV + summary row)
  cmd/benchretrieval/ exact vs HNSW recall + single-query latency sweep
  internal/         shared packages (events, features, retrieval, ranking, ...)
  internal/events/  event schemas, stream names, the Go label rule
python/             offline side, managed with uv (pyproject.toml, uv.lock)
  recsys/           shared library: config (paths, split), labels, data loading,
                    metrics + evaluation (the one retrieval protocol every model uses)
  scripts/          runnable steps (prepare_data.py, ...)
  tests/            pytest
data/               raw and processed KuaiRand data (gitignored)
artifacts/          exported embeddings and model files (gitignored)
results/            CSV timings and generated plots
docs/               plan and write-up material
```

## Invariants — do not break these

- **One label definition**: positive = `is_like == 1` or `long_view == 1` (see `docs/DATA.md`; code in `python/recsys/labels.py` and `go/internal/events/label.go`), used by the ranker, evaluation and joiner alike. Never "any action arrived" — nearly every view has a play-time event.
- **Split by time, never randomly.** Train on earlier days, evaluate on later days. Keep the random-exposure logs as an extra, fairer evaluation set.
- **Fixed event schemas** (JSON):
  - impression: `request_id`, `user_id`, `item_id`, `ts`
  - action: `request_id`, `user_id`, `item_id`, `type`, `value`, `ts`
- **Training/serving parity**: offline training features are produced by replaying history through the same Go consumer that serves online features — not by separate pandas code.
- **Reaction delays are simulated** (KuaiRand rows have one timestamp; the simulator emits the impression at T and actions at T + delay, e.g. `min(play_time, 30s)`). Say so in any write-up.
- **Idempotent, checkpointed stream processing**: ack messages, persist offsets, prefer keyed `SET`s over `INCR`s so restarts don't double-count.
- Stream names: `impressions`, `actions`, and later `training-samples`.

## Measurement

Every phase should end with something that runs and something measured. Log timings to CSV under `results/` and plot with matplotlib. Key metrics: recall@K, AUC, per-stage p50/p99 latency against a budget (e.g. 50 ms total), recall-vs-latency for exact/HNSW/IVF-PQ, feature freshness lag, and (extension) join rate and label accuracy vs wait window.

## Environment notes

- The user develops on Windows. Keep scripts cross-platform where practical; `.gitattributes` normalizes line endings to LF.
- Redis runs in Docker (e.g. `docker run -d --name redis -p 6379:6379 redis:7`).
- Don't commit datasets, model artifacts or virtualenvs (see `.gitignore`).
