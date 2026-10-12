# CLAUDE.md

This file guides Claude Code when working in this repository.

## What this project is

A learning project that builds a small real-time recommender system for a short-video feed, as preparation for the TikTok Software Engineer Graduate role (Recommendation Architecture, Feeds Infrastructure). The full plan, with phases and milestones, is in `docs/PLAN.md` (the original is `Recommender_Overall_Plan.docx`). Read it before starting a new phase.

**The focus is infrastructure, not model accuracy.** Prefer a simple model served correctly, quickly and observably over a sophisticated one. When in doubt, build the thin end-to-end path first, then thicken each stage.

## Current status

Phase 0 (setup) has not started. No code exists yet. Update this section as phases are completed, and tick off milestones in `docs/PLAN.md`.

## Stack and language split

- **Go**: everything online and latency-sensitive — event simulator, feature consumer, serving service, online joiner, load generator.
- **Python**: everything offline — data prep, training (PyTorch matrix factorization, LightGBM ranker), FAISS index benchmark, analysis and plots (pandas, matplotlib).
- **Redis** (single Docker container): Redis Streams as the event log (stands in for Kafka) and Redis as the feature store.
- Python and Go communicate **only through files**: Python exports embeddings (simple binary or JSON) and the LightGBM model (text format); Go loads them at startup. Keep it that way.
- Dataset: **KuaiRand-Pure** (Kuaishou short-video logs, including random-exposure logs).

## Planned layout

Not yet created; follow this unless there is a reason to change it (and update this file if so).

```
go/                 Go module (single go.mod)
  cmd/simulator/    replays KuaiRand logs into Redis Streams
  cmd/consumer/     feature consumer (windows, checkpoints)
  cmd/server/       serving service: retrieve -> pre-rank -> rank -> re-rank
  cmd/joiner/       online joiner (extension)
  cmd/loadgen/      load generator
  internal/         shared packages (events, features, retrieval, ranking, ...)
python/             offline training, FAISS benchmark, analysis
data/               raw and processed KuaiRand data (gitignored)
artifacts/          exported embeddings and model files (gitignored)
results/            CSV timings and generated plots
docs/               plan and write-up material
```

## Invariants — do not break these

- **One label definition**, defined in Phase 0 (e.g. positive = `is_like == 1` or `long_view == 1`), used by the ranker, evaluation and joiner alike. Never "any action arrived" — nearly every view has a play-time event.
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
