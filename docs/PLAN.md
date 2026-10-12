# Real-Time Recommender System: Project Plan

*Preparation project for the TikTok Software Engineer Graduate role (Recommendation Architecture, Feeds Infrastructure). Stack: Go, Python, Redis. Dataset: KuaiRand-Pure.*

---

## Overview

This project builds a small version of the system behind a short-video feed. It combines two pieces:

- a **multi-stage recommender**, served from Go, that turns a request into a ranked feed within a latency budget
- a **streaming pipeline**, also in Go, that keeps user features fresh within seconds of user activity

The recommender reads the fresh features on every request. An optional extension adds an **online joiner**. It matches each impression with the reactions that arrive later and produces labeled training examples, which carries data from serving back into training.

The focus is infrastructure, not model accuracy. A simple model that is served correctly, quickly and reliably shows more of what this role needs than a sophisticated model in a notebook. The stack is deliberately simple so you learn the concepts directly instead of spending weeks configuring heavy frameworks.

### The high-level ideas

- **The recommendation funnel.** No system can score every item on every request, so recommendation runs in stages:
  1. Cheap retrieval narrows the catalog to about a thousand candidates.
  2. A light pre-ranker cuts those to about a hundred.
  3. A heavier ranker orders them.
  4. Re-ranking applies rules such as diversity and freshness.
- **Embedding retrieval.** Users and items are mapped into the same vector space, so retrieval becomes a nearest-neighbor search. Approximate indexes make that search fast at the cost of some recall, and you will measure that tradeoff.
- **Real-time features.** Feature values such as "like rate over the last 5 minutes" update within seconds of a user acting, instead of once a day, so the feed reacts to what the user is doing right now.
- **Training/serving parity.** A model fails silently when its training features are computed differently from the features it sees in serving. Computing both with the same code removes that whole class of bug.
- **Measure, then break it.** Latency budgets, recall-versus-latency curves and freshness lag make the system observable. Failures you inject on purpose show that you understand delivery guarantees and graceful degradation.
- **Delayed feedback (extension).** Reactions arrive after the impression. Deciding how long to wait before labeling an impression is a core tradeoff in training-example generation, and the online joiner makes you face it directly.

### Why KuaiRand-Pure

KuaiRand is a dataset of real interaction logs from the Kuaishou short-video app.

- **Rich feedback per view.** Each logged view records several reactions: click, like, follow, comment, share, long view and play time. The feature pipeline gets interesting events to aggregate, the ranker gets realistic labels, and the joiner gets real signals to join.
- **Natural negatives.** Many views have no positive reaction, so you get a realistic mix of positive and negative examples.
- **Random exposures.** For some users, the app inserted randomly chosen videos into the feed. Reactions to those videos are not shaped by the app's old recommender, so they make a fairer evaluation set.
- **Realistic stream.** The logs have many users, are sparse, and are ordered by time. That is good material for replaying as a live event stream.

Two things to know:

- **Arbitrary recommendations can't be scored.** KuaiRand only records reactions to videos users actually saw, so a simulator cannot answer "how would this user react to this video?" for any other video. That is why closing the feedback loop is skipped by default (see the scope notes at the end).
- **Reaction delays are simulated.** Each row stores a view and its reactions together with one timestamp. The simulator splits each row into an impression at time T and reaction events slightly later. Say so in the write-up.

### Why the simplified stack

Interviewers probe concepts more than experience with particular frameworks: the funnel, freshness, delivery guarantees, late data, latency budgets. Writing the stream processor yourself teaches windowing and checkpointing better than configuring Flink does, and it removes most of the setup pain.

| Industry tool | Used here instead | What you still learn |
|---|---|---|
| Kafka | Redis Streams | Append-only log, consumer groups, acknowledgements, replay from an offset |
| Flink | Your own consumer and joiner, written in Go | Rolling windows, late events, checkpointing, exactly-once processing, interval joins |
| Prometheus + Grafana | Timings logged to CSV, plotted with matplotlib | p50/p99 latency, freshness lag, recall |
| Docker Compose with many services | A single Redis container | All of the above, with little setup |
| Two-tower model (to start) | Matrix factorization | Embedding retrieval; upgrade later |

### Architecture

| Component | Role | Tools | Language |
|---|---|---|---|
| Event simulator | Replays KuaiRand logs in time order; splits each row into an impression and delayed actions | Redis Streams | Go |
| Event log | Streams: `impressions`, `actions` (later `training-samples`) | Redis Streams | – |
| Feature consumer | Rolling windows and checkpoints; writes user and item features | go-redis | Go |
| Feature store | Low-latency per-user and per-item feature reads | Redis | – |
| Offline training | Embeddings and ranking model | PyTorch, LightGBM | Python |
| Offline index benchmark | Recall-versus-latency study | FAISS | Python |
| Serving service | Four-stage funnel within a latency budget | net/http, go-redis, leaves, a pure-Go HNSW library | Go |
| Online joiner (extension) | Joins impressions with delayed actions and emits labeled examples | go-redis | Go |
| Analysis | Recall, latency and freshness charts | pandas, matplotlib | Python |

**Language split.** Go handles the online, latency-sensitive parts. Python handles offline training, the index benchmark and analysis. The two connect through files: Python writes the embeddings and the LightGBM model file, and Go loads them at startup. Real systems separate training and serving the same way, and it is worth explaining in interviews.

---

## Timeline at a glance

The core project takes about 5.5 to 7 weeks part-time. The online joiner extension adds about 1.5 to 2 weeks.

| Phase | Focus | Weeks | Status |
|---|---|---|---|
| 0 | Setup, data, labels and Go basics | 1 | Core |
| 1 | Offline baseline: embeddings, index benchmark, ranker | 1 to 1.5 | Core |
| 2 | Serving in Go: the full funnel | 1 to 1.5 | Core |
| 3 | Real-time features with a Go consumer | 1 to 1.5 | Core |
| 4 | Close the feedback loop | – | Skipped by default |
| 5 | Break things on purpose | 1 | Core |
| 6 | Write-up | 0.5 | Core |
| Ext. | Online joiner | 1.5 to 2 | Extension |

---

## Phases

Each phase ends with something that runs and something you can measure. Tick off milestones as you go.

### Phase 0: Setup, data, labels and Go basics

**Goal:** A working environment, clean data, one label definition and fixed event formats.
**Time:** ~1 week · **Language:** Python, Go

- [x] **Environment.** Install Python (PyTorch, LightGBM, FAISS, pandas, matplotlib) and Go, and run Redis in a Docker container.
- [ ] **Go basics.** Work through the Tour of Go, focusing on structs, slices, maps, interfaces, goroutines and channels. Then write a tiny HTTP server and a tiny Redis client program.
- [x] **Load KuaiRand-Pure.** Inspect the standard and random-exposure logs, the video features and the user features. Check the dataset's documentation for the exact file and field names.
- [x] **Define the label once.** For example, positive means `is_like == 1` or `long_view == 1`. The ranker, the evaluation and the joiner extension all use this definition.
- [x] **Split by time, not randomly.** Train on the earlier days and evaluate on the later days. A random split leaks future information and inflates every metric. Keep the random-exposure logs as an extra, fairer evaluation set.
- [x] **Define event formats** before writing any pipeline: JSON with fixed fields for impressions (`request_id`, `user_id`, `item_id`, `ts`) and actions (`request_id`, `user_id`, `item_id`, `type`, `value`, `ts`).

### Phase 1: Offline baseline

**Goal:** Working models and an index benchmark, with numbers to beat.
**Time:** 1 to 1.5 weeks · **Language:** Python

- [x] **Popularity baseline.** Record its recall@K as a reference point.
- [x] **Matrix factorization.** Learn user and item embeddings and measure recall@K on the later days.
- [x] **FAISS benchmark.** Compare exact search, HNSW and IVF-PQ, and plot recall against p99 latency.
- [x] **Ranker.** Train LightGBM on simple features (user, item and user-item counts and rates) and measure AUC, including on the random-exposure logs.
- [x] **Export artifacts.** Save the user and item embeddings in a simple binary or JSON format, and save the LightGBM model in JSON format (`Booster.dump_model()`) that Go can load.

### Phase 2: Serving in Go

**Goal:** One request in, a ranked feed out, within a latency budget.
**Time:** 1 to 1.5 weeks · **Language:** Go

- [x] **HTTP service** (`net/http`) that loads the embeddings and the LightGBM model at startup.
- [x] **Retrieval, version 1.** Use exact search: loop over every item embedding and compute dot products. With several thousand videos, this takes well under a millisecond.
- [x] **Retrieval, version 2.** Add a pure-Go HNSW library and benchmark it against the exact loop for recall and latency.
- [x] **Pre-rank.** Use a cheap scorer, such as the dot product plus a few features, to cut candidates to about 100.
- [x] **Rank.** Score the remaining candidates with LightGBM. Built with a small Go evaluator of the JSON model dump (`go/internal/ranking/model.go`), because the `leaves` library only reads LightGBM's v3 model format and LightGBM 4.x writes v4.
- [x] **Re-rank.** Cap items per creator, enforce tag diversity and boost fresh items.
- [x] **Latency budget.** Time each stage, set a budget (for example 50 ms total) and enforce it. Load-test with k6 or a small Go load generator built with goroutines, and record p50 and p99 for each stage.

> Tip: get one thin path working end to end (one feature, one model, one request) before you build out each stage.

### Phase 3: Real-time features

**Goal:** Serving reads features that are seconds old, not days old.
**Time:** 1 to 1.5 weeks · **Language:** Go

- [x] **Simulator.** Replay KuaiRand logs in timestamp order at a chosen speedup. Split each row into an impression at T and actions at T plus a delay (for example `min(play_time, 30 s)`).
- [x] **Go feature consumer** reading the `actions` stream through a Redis Streams consumer group. It computes:
  - the last N items each user watched
  - each user's like rate and long-view rate over 5-minute and 1-hour windows
  - per-tag affinity scores
  - each item's 15-minute completion velocity
- [x] **Checkpointing.** Acknowledge messages and save the last processed offset, so the consumer can resume after a restart.
- [x] **Wire up serving** to read these features from Redis.
- [x] **Freshness metric.** Measure the lag from an event happening to its feature being readable, and graph it.
- [x] **Training/serving parity.** Generate offline training features by replaying history through the same Go consumer, not through separate pandas code. This is the most important design decision in the project.

### Phase 4: Close the feedback loop (skipped by default)

KuaiRand cannot say how a user would react to a video they never saw, so a realistic closed loop isn't possible with it alone. If you want this phase anyway, run it as a separate experiment on KuaiRec's small, nearly fully observed matrix:

- the serving service logs impressions
- the simulator looks up the true reaction in KuaiRec
- you compare feed quality with stale features against real-time features

The online joiner extension is a more job-relevant way to show data flowing from serving back into training.

### Phase 5: Break things on purpose

**Goal:** Show that you understand delivery guarantees and graceful degradation.
**Time:** ~1 week · **Language:** Go

- [ ] **Exactly-once processing.** Kill the consumer mid-stream and check whether anything is double-counted on restart. Fix it with checkpoints plus idempotent writes, such as keyed SETs instead of INCRs.
- [ ] **Late data.** Inject out-of-order and delayed events. Add a lateness allowance (a simple watermark) and measure how much data gets dropped.
- [ ] **Index staleness.** Add new items without rebuilding the HNSW index and measure how recall decays. Compare incremental adds with periodic rebuilds.
- [ ] **Overload.** Push traffic past capacity and confirm the service degrades gracefully, for example by skipping the ranker and serving pre-ranked results or popular items.

### Phase 6: Write-up

**Goal:** A README that tells the story with evidence.
**Time:** a few days

- [ ] Architecture diagram and the language split
- [ ] Recall-versus-latency plots: FAISS offline, and exact versus HNSW in Go
- [ ] Per-stage latency budget with measured p50 and p99
- [ ] Feature freshness graph
- [ ] One short section per injected failure: what broke, how you detected it, how you fixed it
- [ ] A note that reaction delays are simulated from KuaiRand's single-timestamp rows
- [ ] A short section mapping your components to Kafka and Flink concepts

> Interviewers will care more about the failure section than about model accuracy.

---

## Extension: Online joiner

**Goal:** Turn the event stream into labeled training examples in real time, which is the "training examples generation" part of the job description.
**Time:** 1.5 to 2 weeks · **Language:** Go

The joiner reads both the `impressions` and `actions` streams. It holds each impression in memory for a fixed wait window, attaches any actions that arrive with the same `request_id`, applies the Phase 0 label rule, and writes the finished example to a `training-samples` stream.

- [ ] **Buffer impressions** in a map keyed by `request_id`, with an expiry time for each one.
- [ ] **Attach actions** as they arrive. Use the Phase 0 label rule (liked or long view), not "any action arrived", because nearly every view has a play-time event.
- [ ] **Time out.** When the wait window passes (for example 30 to 60 s of event time), emit the example: positive if the rule matched, otherwise negative.
- [ ] **Handle late actions.** Count actions that arrive after their impression was already emitted. Decide whether to drop them or emit a correction, and document the choice.
- [ ] **Snapshot features.** Attach the features that serving actually used, read at impression time, so training sees exactly what serving saw. This is the cleanest fix for training/serving skew.
- [ ] **Checkpoint state.** Persist the buffer and stream offsets, so a restart neither loses nor duplicates examples. Test it the same way as in Phase 5.
- [ ] **Validate.** Compare the joiner's labels against labels computed offline from the raw logs. The match rate should be close to 100%, and every mismatch should have an explanation.
- [ ] **Measure:**
  - join rate
  - end-to-end lag from impression to finished example
  - buffer memory
  - how label accuracy changes as you shorten or lengthen the wait window

> The wait-window tradeoff is a strong interview topic. A longer window gives more accurate labels but staler training data and more memory. A shorter one gives fresher data but mislabels slow positives as negatives.

**Natural next step:** online training. Use a small Python trainer that consumes `training-samples` in mini-batches and tracks prequential AUC, which scores each example before training on it.

---

## Talking about it in interviews

| Concept | Where it shows up | Industry equivalent to mention |
|---|---|---|
| Partitions, offsets, consumer groups | Redis Streams consumer groups (Phase 3) | Kafka topics and consumer groups |
| Windowing and late data | Go consumer windows and lateness allowance (Phases 3, 5) | Flink windows and watermarks |
| Exactly-once processing | Checkpoints plus idempotent writes (Phase 5) | Flink checkpoints, Kafka transactions |
| Recall vs latency | FAISS benchmark (Phase 1), exact vs HNSW in Go (Phase 2) | ANN serving at scale |
| Latency budgets, tail latency | Per-stage timing (Phase 2) | p99 SLOs in production services |
| Training/serving skew | One consumer for both training and serving features (Phase 3); feature snapshots (joiner) | Feature stores, point-in-time joins |
| Graceful degradation | Overload test (Phase 5) | Load shedding, fallback paths |
| Delayed feedback, interval joins | Online joiner (extension) | Flink interval joins, real-time training-sample pipelines |

A good framing: *"I built the stream processor and the joiner myself to understand windowing, state and checkpointing, and here is how each piece maps to Kafka and Flink."* Read the Kafka and Flink docs on those topics so you can make that mapping confidently.

---

## Other optional extensions

- **Two-tower retrieval.** Replace matrix factorization with a two-tower model, export the user tower to ONNX, and run it in Go with `onnxruntime_go`.
- **Sequential ranker.** Add a small DIN-style ranker that, for each candidate, weighs the user's last N videos by how relevant they are to it. Compare its accuracy and p99 latency against LightGBM.
- **Swap in Kafka.** Replace Redis Streams with Kafka or Redpanda once everything works. Partitions and offsets come up often in system design interviews.
- **C++ hot path.** Port one component, such as the exact-search loop or the joiner, to C++ and compare its performance with Go.

---

## Keeping scope under control

- **Build thin, then thick.** A system that runs end to end, even badly, is easier to improve than polished components that don't connect.
- **Keep the models simple.** This role screens for reliability, latency and data correctness, not model sophistication.
- **If time is short,** finish the core phases (0, 1, 2, 3, 5, 6) before starting the joiner.
- **Keep up interview basics.** Continue data structures and algorithms practice in Go, Java or C++ alongside the project, and work a few system design problems, such as designing a feed or a real-time counter.