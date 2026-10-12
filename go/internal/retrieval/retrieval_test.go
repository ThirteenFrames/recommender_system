package retrieval

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"testing"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
)

func randomEmbeddings(rng *rand.Rand, n, dim int) *artifacts.Embeddings {
	data := make([]float32, n*dim)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}
	return &artifacts.Embeddings{N: n, Dim: dim, Data: data}
}

func TestExactMatchesFullSort(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	items := randomEmbeddings(rng, 2000, 16)
	query := randomEmbeddings(rng, 1, 16).Row(0)

	all := make([]Candidate, items.N)
	for i := range all {
		all[i] = Candidate{ItemID: int32(i), Score: dot(query, items.Row(i))}
	}
	sort.Slice(all, func(a, b int) bool { return all[a].Score > all[b].Score })

	for _, k := range []int{1, 10, 1000, 5000} {
		got := NewExact(items).Retrieve(query, k)
		want := all[:min(k, items.N)]
		if len(got) != len(want) {
			t.Fatalf("k=%d: got %d candidates, want %d", k, len(got), len(want))
		}
		for i := range want {
			if got[i].ItemID != want[i].ItemID {
				t.Fatalf("k=%d: rank %d is item %d, want %d", k, i, got[i].ItemID, want[i].ItemID)
			}
		}
	}
}

// TestParityWithPython checks Go reproduces the exact top-10 that Python computed at export
// time. Skipped when artifacts haven't been exported (they are gitignored).
func TestParityWithPython(t *testing.T) {
	dir := filepath.Join("..", "..", "..", "artifacts", "serving")
	if _, err := os.Stat(filepath.Join(dir, "manifest.json")); err != nil {
		t.Skip("no exported artifacts; run python/scripts/export_artifacts.py")
	}
	a, err := artifacts.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	r := NewExact(a.Items)
	for _, pc := range a.Manifest.ParityChecks {
		got := r.Retrieve(a.Users.Row(pc.UserID), len(pc.TopItems))
		for i, want := range pc.TopItems {
			if got[i].ItemID != want {
				t.Errorf("user %d rank %d: item %d, Python says %d", pc.UserID, i, got[i].ItemID, want)
			}
			if d := math.Abs(float64(got[i].Score - pc.TopScores[i])); d > 1e-4 {
				t.Errorf("user %d rank %d: score %f, Python says %f", pc.UserID, i, got[i].Score, pc.TopScores[i])
			}
		}
	}
}

func BenchmarkExact(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	items := randomEmbeddings(rng, 7583, 32)
	query := randomEmbeddings(rng, 1, 32).Row(0)
	r := NewExact(items)
	for _, k := range []int{100, 1000} {
		b.Run("k="+strconv.Itoa(k), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				r.Retrieve(query, k)
			}
		})
	}
}
