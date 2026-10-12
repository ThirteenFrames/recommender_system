// Command server is the serving service: one request in, a ranked feed out.
//
// Funnel: features (real-time user features + seen set from Redis, written by cmd/consumer)
// -> retrieve 1000 unseen (exact dot product or HNSW over MF embeddings; popularity for cold
// users) -> pre-rank to 100 (dot + w*log1p(popularity)) -> rank (passthrough until LightGBM)
// -> re-rank to k (author cap, tag diversity), within a latency budget.
//
//	go run ./cmd/server -artifacts ../artifacts/serving
//	curl "localhost:8080/recommend?user_id=0&k=10"
package main

import (
	"context"
	"encoding/json"
	"flag"
	"log"
	"net/http"
	"strconv"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/featurestore"
	"github.com/ThirteenFrames/recommender_system/go/internal/pipeline"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

const (
	defaultK = 50
	maxK     = 100 // the pre-rank output size
)

type server struct {
	nUsers int
	p      *pipeline.Pipeline
}

// Response is the /recommend body; cmd/loadgen decodes it to collect per-stage timings.
type Response struct {
	UserID     int                   `json:"user_id"`
	Source     string                `json:"source"`
	Items      []retrieval.Candidate `json:"items"`
	TimingsUS  map[string]float64    `json:"timings_us"`
	Skipped    []string              `json:"skipped,omitempty"`
	OverBudget bool                  `json:"over_budget"`
	Relaxed    int                   `json:"rerank_relaxed"`
	Filtered   int                   `json:"seen_filtered"`
	FeaturesAt int64                 `json:"features_as_of,omitempty"` // event time of the user's features
}

func (s *server) recommend(w http.ResponseWriter, r *http.Request) {
	userID, err := strconv.Atoi(r.URL.Query().Get("user_id"))
	if err != nil || userID < 0 || userID >= s.nUsers {
		http.Error(w, "user_id must be an integer in [0, n_users)", http.StatusBadRequest)
		return
	}
	k := defaultK
	if v := r.URL.Query().Get("k"); v != "" {
		if k, err = strconv.Atoi(v); err != nil || k < 1 || k > maxK {
			http.Error(w, "k must be an integer in [1, 100]", http.StatusBadRequest)
			return
		}
	}

	res := s.p.Recommend(r.Context(), userID, k)
	t := res.Timings
	resp := Response{
		UserID: userID, Source: res.Source, Items: res.Items, Skipped: res.Skipped,
		OverBudget: res.OverBudget, Relaxed: res.Relaxed, Filtered: res.Filtered,
		TimingsUS: map[string]float64{
			"features": us(t.Features), "retrieve": us(t.Retrieve), "prerank": us(t.Prerank),
			"rank": us(t.Rank), "rerank": us(t.Rerank), "total": us(t.Total),
		},
	}
	if res.User.Features != nil {
		resp.FeaturesAt = res.User.Features.AsOf
	}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(resp); err != nil {
		log.Printf("encode response: %v", err)
	}
}

func us(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }

func main() {
	addr := flag.String("addr", ":8080", "listen address")
	dir := flag.String("artifacts", "../artifacts/serving", "directory written by export_artifacts.py")
	budget := flag.Duration("budget", 50*time.Millisecond, "per-request latency budget")
	retrieverName := flag.String("retriever", "exact", "exact or hnsw")
	ef := flag.Int("ef", retrieval.DefaultHNSWConfig.EfSearch, "HNSW search beam width (raised to k when smaller)")
	redisAddr := flag.String("redis", "localhost:6379", "feature store; empty to serve without it")
	featureTimeout := flag.Duration("feature-timeout", 5*time.Millisecond, "feature store timeout per request")
	flag.Parse()

	t := time.Now()
	art, err := artifacts.Load(*dir)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("loaded artifacts from %s in %v: %d users, %d items, dim %d (exported %s)",
		*dir, time.Since(t).Round(time.Millisecond), art.Manifest.NUsers, art.Manifest.NItems,
		art.Manifest.Dim, art.Manifest.CreatedUTC)

	var retriever retrieval.Retriever
	switch *retrieverName {
	case "exact":
		retriever = retrieval.NewExact(art.Items)
	case "hnsw":
		hcfg := retrieval.DefaultHNSWConfig
		hcfg.EfSearch = *ef
		t := time.Now()
		retriever = retrieval.NewHNSW(art.Items, hcfg)
		log.Printf("built HNSW (M=%d, efConstruction=%d, efSearch=%d) in %v",
			hcfg.M, hcfg.EfConstruction, hcfg.EfSearch, time.Since(t).Round(time.Millisecond))
	default:
		log.Fatalf("unknown -retriever %q (want exact or hnsw)", *retrieverName)
	}

	var store pipeline.FeatureSource
	if *redisAddr != "" {
		// ContextTimeoutEnabled: without it go-redis ignores the per-request deadline and a
		// stalled Redis blocks requests for seconds (measured: 5 s with Redis paused). MinIdleConns
		// keeps warm connections: dialing through Docker Desktop costs ~6 ms, over the timeout.
		rdb := redis.NewClient(&redis.Options{Addr: *redisAddr, PoolSize: 256, MinIdleConns: 64, ContextTimeoutEnabled: true})
		if err := rdb.Ping(context.Background()).Err(); err != nil {
			log.Printf("feature store %s unreachable (%v); requests will degrade until it is up", *redisAddr, err)
		}
		store = featurestore.NewRedis(rdb)
	}

	cfg := pipeline.DefaultConfig(art.Manifest)
	cfg.Budget = *budget
	cfg.FeatureTimeout = *featureTimeout
	s := &server{
		nUsers: art.Manifest.NUsers,
		p:      pipeline.New(art, retriever, pipeline.Passthrough{}, store, cfg),
	}
	log.Printf("funnel: features (redis %q) -> retrieve %d (%s) -> pre-rank %d (w=%.2f) -> rank (passthrough) -> re-rank; budget %v",
		*redisAddr, cfg.RetrieveK, *retrieverName, cfg.PrerankK, cfg.PrerankWeight, cfg.Budget)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /recommend", s.recommend)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok\n")) })
	log.Printf("listening on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, mux))
}
