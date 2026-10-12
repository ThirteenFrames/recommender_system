# Real-Time Recommender System

A small version of the system behind a short-video feed: a multi-stage recommender served from Go (retrieval → pre-rank → rank → re-rank within a latency budget) plus a Go streaming pipeline that keeps user features fresh within seconds. Built on the KuaiRand-Pure dataset with Go, Python and Redis.

See [`docs/PLAN.md`](docs/PLAN.md) for the full plan and milestones.

*Work in progress — this README will become the write-up (Phase 6).*
