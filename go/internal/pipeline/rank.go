package pipeline

import (
	"context"

	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

// Ranker orders the pre-ranked candidates with the heavy model, using the user's
// real-time features (internal/ranking: LightGBM). An error skips the stage.
type Ranker interface {
	Rank(ctx context.Context, userID int, user UserContext, cands []retrieval.Candidate) ([]retrieval.Candidate, error)
}

// Passthrough keeps the pre-rank order (serving without a ranker model).
type Passthrough struct{}

func (Passthrough) Rank(_ context.Context, _ int, _ UserContext, cands []retrieval.Candidate) ([]retrieval.Candidate, error) {
	return cands, nil
}
