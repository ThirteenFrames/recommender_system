package pipeline

import "github.com/ThirteenFrames/recommender_system/go/internal/retrieval"

// Ranker orders the pre-ranked candidates with the heavy model, using the user's
// real-time features.
type Ranker interface {
	Rank(userID int, user UserContext, cands []retrieval.Candidate) []retrieval.Candidate
}

// Passthrough keeps the pre-rank order. It stands in until the LightGBM ranker exists
// (deferred until the Phase 3 consumer can produce its features).
type Passthrough struct{}

func (Passthrough) Rank(_ int, _ UserContext, cands []retrieval.Candidate) []retrieval.Candidate {
	return cands
}
