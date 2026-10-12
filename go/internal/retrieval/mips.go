package retrieval

import (
	"math"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
)

// Maximum-inner-product search with an L2 index: inner product is not a metric and HNSW
// recall collapses on it, so items get one extra coordinate sqrt(maxNorm^2 - |x|^2) and
// queries a 0, which makes the L2 nearest neighbour the inner-product maximum. This mirrors
// python/recsys/ann.py.

// MIPSItems returns each item vector with the extra coordinate sqrt(maxNorm^2 - |x|^2).
func MIPSItems(items *artifacts.Embeddings) [][]float32 {
	norms := make([]float64, items.N)
	maxNorm := 0.0
	for i := range norms {
		for _, v := range items.Row(i) {
			norms[i] += float64(v) * float64(v)
		}
		maxNorm = max(maxNorm, norms[i])
	}
	out := make([][]float32, items.N)
	for i := range out {
		out[i] = append(append(make([]float32, 0, items.Dim+1), items.Row(i)...), float32(math.Sqrt(maxNorm-norms[i])))
	}
	return out
}

// Recall is the mean fraction of each exact top-k list that approx also returned.
func Recall(approx, exact [][]Candidate) float64 {
	total := 0.0
	for i := range exact {
		want := make(map[int32]bool, len(exact[i]))
		for _, c := range exact[i] {
			want[c.ItemID] = true
		}
		hit := 0
		for _, c := range approx[i] {
			if want[c.ItemID] {
				hit++
			}
		}
		total += float64(hit) / float64(len(exact[i]))
	}
	return total / float64(len(exact))
}
