package retrieval

import (
	"math/rand"
	"runtime"
	"sort"
	"sync"

	"github.com/fogfish/hnsw"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
)

// HNSWConfig: M is the graph degree (2M at layer 0); EfConstruction the build-time beam
// width; EfSearch the query-time beam width (raised to k when k is larger).
type HNSWConfig struct {
	M, EfConstruction, EfSearch int
	Seed                        int64
}

// DefaultHNSWConfig matches the FAISS benchmark (python/recsys/ann.py). On the real
// embeddings it gives recall 0.988 at k=100 and 0.996 at k=1000 against exact search.
var DefaultHNSWConfig = HNSWConfig{M: 32, EfConstruction: 200, EfSearch: 128, Seed: 1}

// HNSW is approximate maximum-inner-product search over item embeddings, using the
// github.com/fogfish/hnsw graph (standard HNSW search, Windows-compatible) on MIPS-
// transformed vectors (see mips.go). Search takes ef per call, so it is safe for
// concurrent requests.
type HNSW struct {
	g     *hnsw.HNSW[node]
	items *artifacts.Embeddings
	ef    int
}

type node struct {
	ID int32
	V  []float32
}

// l2Surface is the graph's distance; Equal identifies a node by item id.
type l2Surface struct{}

func (l2Surface) Distance(a, b node) float32 {
	var s float32
	for i := range a.V {
		d := a.V[i] - b.V[i]
		s += d * d
	}
	return s
}

func (l2Surface) Equal(a, b node) bool { return a.ID == b.ID }

// NewHNSW builds the graph with parallel inserts. Insert order varies between runs, so the
// graph (not its recall) is nondeterministic.
func NewHNSW(items *artifacts.Embeddings, cfg HNSWConfig) *HNSW {
	g := hnsw.New[node](l2Surface{},
		hnsw.WithM(cfg.M), hnsw.WithDefaultM0(), hnsw.WithDefaultL(),
		hnsw.WithEfConstruction(cfg.EfConstruction),
		// The library reads its random source from every inserting goroutine.
		hnsw.WithRandomSource(&lockedSource{src: rand.NewSource(cfg.Seed)}),
	)
	aug := MIPSItems(items)
	// The first insert creates the entry point; do it alone so workers never race on it.
	g.Insert(node{ID: 0, V: aug[0]})
	work := make(chan int32)
	var wg sync.WaitGroup
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for id := range work {
				g.Insert(node{ID: id, V: aug[id]})
			}
		}()
	}
	for id := 1; id < items.N; id++ {
		work <- int32(id)
	}
	close(work)
	wg.Wait()
	return &HNSW{g: g, items: items, ef: cfg.EfSearch}
}

// WithEfSearch returns a retriever over the same graph with a different search beam width.
func (h *HNSW) WithEfSearch(ef int) *HNSW { return &HNSW{g: h.g, items: h.items, ef: ef} }

// Len is the number of items in the graph.
func (h *HNSW) Len() int { return h.g.Size() }

func (h *HNSW) Retrieve(query []float32, k int) []Candidate {
	q := node{ID: -1, V: append(append(make([]float32, 0, len(query)+1), query...), 0)}
	found := h.g.Search(q, k, max(h.ef, k))
	out := make([]Candidate, len(found))
	for i, n := range found {
		out[i] = Candidate{ItemID: n.ID, Score: dot(query, h.items.Row(int(n.ID)))}
	}
	sort.Slice(out, func(a, b int) bool {
		if out[a].Score != out[b].Score {
			return out[a].Score > out[b].Score
		}
		return out[a].ItemID < out[b].ItemID
	})
	return out
}

type lockedSource struct {
	mu  sync.Mutex
	src rand.Source
}

func (s *lockedSource) Int63() int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.src.Int63()
}

func (s *lockedSource) Seed(seed int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.src.Seed(seed)
}
