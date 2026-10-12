package pipeline

import (
	"context"

	"github.com/ThirteenFrames/recommender_system/go/internal/features"
)

// UserContext is what the feature store knows about the user at request time.
type UserContext struct {
	Features *features.UserFeatures // evaluated at AsOf; nil if the feature store is unavailable
	Seen     map[int32]struct{}     // every video the user has watched
	AsOf     int64                  // event time the features describe (the stream's watermark)
}

// FeatureSource reads a user's real-time features (internal/featurestore reads them from
// Redis, where cmd/consumer writes them).
type FeatureSource interface {
	Fetch(ctx context.Context, userID int) (UserContext, error)
}
