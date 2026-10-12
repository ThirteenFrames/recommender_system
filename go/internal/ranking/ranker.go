package ranking

import (
	"context"
	"sort"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/features"
	"github.com/ThirteenFrames/recommender_system/go/internal/pipeline"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

// ItemSource reads real-time item features for a batch of candidates
// (internal/featurestore reads them from Redis in one round trip).
type ItemSource interface {
	Items(ctx context.Context, ids []int32, at int64) ([]features.ItemFeatures, error)
}

// Ranker scores candidates with the LightGBM model on real-time user and item features and
// orders them by predicted probability of a positive (like or long view).
type Ranker struct {
	model *Model
	items ItemSource
	meta  []artifacts.ItemMeta
}

func NewRanker(model *Model, items ItemSource, meta []artifacts.ItemMeta) *Ranker {
	return &Ranker{model: model, items: items, meta: meta}
}

// Rank scores and sorts the candidates. An error (feature store down) makes the pipeline
// skip the stage and keep the pre-rank order.
func (r *Ranker) Rank(ctx context.Context, _ int, user pipeline.UserContext, cands []retrieval.Candidate) ([]retrieval.Candidate, error) {
	ids := make([]int32, len(cands))
	for i, c := range cands {
		ids[i] = c.ItemID
	}
	itemFeats, err := r.items.Items(ctx, ids, user.AsOf)
	if err != nil {
		return nil, err
	}
	out := make([]retrieval.Candidate, len(cands))
	for i, c := range cands {
		p := r.model.Predict(Vector(user.Features, itemFeats[i], r.meta[c.ItemID]))
		out[i] = retrieval.Candidate{ItemID: c.ItemID, Score: float32(p)}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a].Score > out[b].Score })
	return out, nil
}
