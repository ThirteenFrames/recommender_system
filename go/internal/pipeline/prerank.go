package pipeline

import (
	"math"
	"sort"

	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

// Prerank rescores candidates with dot(user, item) + weight * log1p(popularity) and keeps
// the best k. It mirrors python/recsys/prerank.py; keep the two in sync. Ties keep the
// candidates' incoming order, like Python's stable argsort.
func Prerank(user []float32, cands []retrieval.Candidate, items itemVectors, popCount []float32,
	weight float32, k int) []retrieval.Candidate {
	out := make([]retrieval.Candidate, len(cands))
	for i, c := range cands {
		pop := float32(math.Log1p(float64(popCount[c.ItemID])))
		out[i] = retrieval.Candidate{ItemID: c.ItemID, Score: dot(user, items.Row(int(c.ItemID))) + weight*pop}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a].Score > out[b].Score })
	return out[:min(k, len(out))]
}

type itemVectors interface {
	Row(i int) []float32
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
