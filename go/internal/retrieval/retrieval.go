// Package retrieval narrows the catalog to the top candidates for a user vector.
package retrieval

import (
	"container/heap"
	"sort"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
)

// Candidate is a retrieved item and its retrieval score.
type Candidate struct {
	ItemID int32   `json:"item_id"`
	Score  float32 `json:"score"`
}

// Retriever returns the k highest-scoring items for a query vector, best first.
// Exact search is version 1; HNSW (version 2) will implement the same interface.
type Retriever interface {
	Retrieve(query []float32, k int) []Candidate
}

// Exact scores every item by dot product. With ~7.6k items x 32 dims this is a few
// hundred thousand multiply-adds per request.
type Exact struct {
	items *artifacts.Embeddings
}

func NewExact(items *artifacts.Embeddings) *Exact { return &Exact{items: items} }

func (e *Exact) Retrieve(query []float32, k int) []Candidate {
	k = min(k, e.items.N)
	if k <= 0 {
		return nil
	}
	h := make(minHeap, 0, k)
	for i := 0; i < e.items.N; i++ {
		s := dot(query, e.items.Row(i))
		if len(h) < k {
			heap.Push(&h, Candidate{ItemID: int32(i), Score: s})
		} else if s > h[0].Score {
			h[0] = Candidate{ItemID: int32(i), Score: s}
			heap.Fix(&h, 0)
		}
	}
	out := []Candidate(h)
	sort.Slice(out, func(a, b int) bool {
		if out[a].Score != out[b].Score {
			return out[a].Score > out[b].Score
		}
		return out[a].ItemID < out[b].ItemID // match numpy's stable argsort on ties
	})
	return out
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// minHeap keeps the k best candidates seen so far; the worst is at the root.
type minHeap []Candidate

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i].Score < h[j].Score }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x any)        { *h = append(*h, x.(Candidate)) }
func (h *minHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}
