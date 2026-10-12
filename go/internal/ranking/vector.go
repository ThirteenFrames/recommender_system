// Package ranking scores pre-ranked candidates with the LightGBM ranker.
//
// The feature vector is defined here, once: cmd/featurereplay writes training rows with
// Vector, and the serving Ranker scores candidates with Vector. Training and serving cannot
// disagree on a feature's definition or order.
package ranking

import (
	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/features"
)

// FeatureNames is the model's input order. Changing it requires regenerating training data
// and retraining; Load refuses a model trained on a different list.
var FeatureNames = []string{
	// user, real time
	"views_5m", "views_1h", "like_rate_5m", "like_rate_1h", "long_view_rate_5m", "long_view_rate_1h", "recent_len",
	// user x item
	"tag_affinity",
	// item, real time
	"item_completions_15m", "item_views_24h", "item_like_rate_24h", "item_long_view_rate_24h",
	// item, static
	"duration_s",
}

// Vector builds the model input for one (user, item) pair. u may be nil (no real-time
// features yet), which reads as all zeros - the same as the offline replay for a new user.
func Vector(u *features.UserFeatures, it features.ItemFeatures, meta artifacts.ItemMeta) []float64 {
	var uf features.UserFeatures
	if u != nil {
		uf = *u
	}
	duration := -1.0 // missing
	if meta.DurationMS > 0 {
		duration = meta.DurationMS / 1000
	}
	return []float64{
		float64(uf.Views5m), float64(uf.Views1h), uf.LikeRate5m, uf.LikeRate1h, uf.LongViewRate5m, uf.LongViewRate1h,
		float64(len(uf.Recent)),
		uf.TagAffinity[meta.PrimaryTag()],
		float64(it.Completions15m), float64(it.Views24h), it.LikeRate24h, it.LongViewRate24h,
		duration,
	}
}
