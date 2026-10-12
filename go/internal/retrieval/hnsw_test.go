package retrieval

import (
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
)

func recallVsExact(t testing.TB, items *artifacts.Embeddings, queries [][]float32, h Retriever, k int) float64 {
	t.Helper()
	exact := NewExact(items)
	var approx, truth [][]Candidate
	for _, q := range queries {
		approx = append(approx, h.Retrieve(q, k))
		truth = append(truth, exact.Retrieve(q, k))
	}
	return Recall(approx, truth)
}

func TestHNSWOnRandomVectors(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	items := randomEmbeddings(rng, 2000, 16)
	h := NewHNSW(items, HNSWConfig{M: 16, EfConstruction: 100, EfSearch: 100, Seed: 1})
	if h.Len() != items.N {
		t.Fatalf("graph has %d nodes, want %d", h.Len(), items.N)
	}
	queries := make([][]float32, 50)
	for i := range queries {
		queries[i] = randomEmbeddings(rng, 1, 16).Row(0)
	}
	// Isotropic Gaussians are a hard case for HNSW: this light config gets ~0.89 whether the
	// graph is built in parallel or sequentially, so the bar only catches a broken graph.
	if r := recallVsExact(t, items, queries, h, 10); r < 0.85 {
		t.Fatalf("recall@10 %.3f, want >= 0.85", r)
	}
	got := h.Retrieve(queries[0], 10)
	for i := 1; i < len(got); i++ {
		if got[i].Score > got[i-1].Score {
			t.Fatalf("results not sorted best first: %v", got)
		}
	}
}

// TestHNSWRecallOnRealEmbeddings checks recall against exact search on the exported MF
// embeddings, with the default config. Skipped without artifacts.
func TestHNSWRecallOnRealEmbeddings(t *testing.T) {
	dir := filepath.Join("..", "..", "..", "artifacts", "serving")
	if _, err := os.Stat(filepath.Join(dir, "manifest.json")); err != nil {
		t.Skip("no exported artifacts; run python/scripts/export_artifacts.py")
	}
	a, err := artifacts.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	h := NewHNSW(a.Items, DefaultHNSWConfig)
	rng := rand.New(rand.NewSource(0))
	var queries [][]float32
	for len(queries) < 300 {
		if u := rng.Intn(a.Manifest.NUsers); a.Known[u] {
			queries = append(queries, a.Users.Row(u))
		}
	}
	for _, tc := range []struct {
		k   int
		min float64
	}{{100, 0.97}, {1000, 0.98}} {
		r := recallVsExact(t, a.Items, queries, h, tc.k)
		t.Logf("k=%d ef=max(%d, k): recall %.3f", tc.k, DefaultHNSWConfig.EfSearch, r)
		if r < tc.min {
			t.Errorf("k=%d recall %.3f, want >= %.2f", tc.k, r, tc.min)
		}
	}
}

func BenchmarkHNSW(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	items := randomEmbeddings(rng, 7583, 32)
	query := randomEmbeddings(rng, 1, 32).Row(0)
	h := NewHNSW(items, DefaultHNSWConfig)
	b.ResetTimer()
	for _, k := range []int{100, 1000} {
		b.Run("k="+strconv.Itoa(k), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				h.Retrieve(query, k)
			}
		})
	}
}
