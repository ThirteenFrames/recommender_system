// Command server is the serving service: one request in, a ranked feed out.
//
// Thin path for now: retrieve (exact dot product over MF embeddings) and return the top k.
// Cold users (no learned embedding) get the popularity fallback. Pre-rank, rank and
// re-rank will slot in after retrieval; seen-video filtering waits for the Phase 3
// feature store.
//
//	go run ./cmd/server -artifacts ../artifacts/serving
//	curl "localhost:8080/recommend?user_id=0&k=10"
package main

import (
	"encoding/json"
	"flag"
	"log"
	"net/http"
	"strconv"
	"time"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

const (
	defaultK = 50
	maxK     = 1000
)

type server struct {
	art       *artifacts.Artifacts
	retriever retrieval.Retriever
}

type response struct {
	UserID    int                   `json:"user_id"`
	Source    string                `json:"source"` // "mf" or "popularity"
	Items     []retrieval.Candidate `json:"items"`
	TimingsUS map[string]float64    `json:"timings_us"`
}

func (s *server) recommend(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	userID, err := strconv.Atoi(r.URL.Query().Get("user_id"))
	if err != nil || userID < 0 || userID >= s.art.Manifest.NUsers {
		http.Error(w, "user_id must be an integer in [0, n_users)", http.StatusBadRequest)
		return
	}
	k := defaultK
	if v := r.URL.Query().Get("k"); v != "" {
		if k, err = strconv.Atoi(v); err != nil || k < 1 || k > maxK {
			http.Error(w, "k must be an integer in [1, 1000]", http.StatusBadRequest)
			return
		}
	}

	resp := response{UserID: userID, TimingsUS: map[string]float64{}}
	t := time.Now()
	if s.art.Known[userID] {
		resp.Source = "mf"
		resp.Items = s.retriever.Retrieve(s.art.Users.Row(userID), k)
	} else {
		resp.Source = "popularity"
		pop := s.art.Popularity
		for i := 0; i < k && i < len(pop.Items); i++ {
			resp.Items = append(resp.Items, retrieval.Candidate{ItemID: pop.Items[i], Score: float32(pop.Scores[i])})
		}
	}
	resp.TimingsUS["retrieve"] = us(time.Since(t))
	resp.TimingsUS["total"] = us(time.Since(start))

	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(resp); err != nil {
		log.Printf("encode response: %v", err)
	}
}

func us(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }

func main() {
	addr := flag.String("addr", ":8080", "listen address")
	dir := flag.String("artifacts", "../artifacts/serving", "directory written by export_artifacts.py")
	flag.Parse()

	t := time.Now()
	art, err := artifacts.Load(*dir)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("loaded artifacts from %s in %v: %d users, %d items, dim %d (exported %s)",
		*dir, time.Since(t).Round(time.Millisecond), art.Manifest.NUsers, art.Manifest.NItems,
		art.Manifest.Dim, art.Manifest.CreatedUTC)

	s := &server{art: art, retriever: retrieval.NewExact(art.Items)}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /recommend", s.recommend)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok\n")) })
	log.Printf("listening on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, mux))
}
