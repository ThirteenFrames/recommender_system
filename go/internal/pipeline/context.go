package pipeline

import (
	"context"

	"github.com/ThirteenFrames/recommender_system/go/internal/features"
)

// UserContext is what the feature store knows about the user at request time.
type UserContext struct {
	Features *features.UserFeatures // nil if the user has no real-time features yet
	Seen     map[int32]struct{}     // every video the user has watched
}

// FeatureSource reads a user's real-time features (internal/featurestore reads them from
// Redis, where cmd/consumer writes them).
type FeatureSource interface {
	Fetch(ctx context.Context, userID int) (UserContext, error)
}
