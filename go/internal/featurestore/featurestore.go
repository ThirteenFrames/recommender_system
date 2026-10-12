// Package featurestore reads the real-time features cmd/consumer writes to Redis.
package featurestore

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/features"
	"github.com/ThirteenFrames/recommender_system/go/internal/pipeline"
)

type Redis struct{ rdb *redis.Client }

func NewRedis(rdb *redis.Client) *Redis { return &Redis{rdb: rdb} }

// Fetch reads the user's features and seen set in one pipelined round trip. A user the
// consumer has not seen yet gets an empty context, not an error.
func (r *Redis) Fetch(ctx context.Context, userID int) (pipeline.UserContext, error) {
	id := int64(userID)
	pipe := r.rdb.Pipeline()
	feat := pipe.Get(ctx, features.UserKey(id))
	seen := pipe.SMembers(ctx, features.SeenKey(id))
	if _, err := pipe.Exec(ctx); err != nil && !errors.Is(err, redis.Nil) {
		return pipeline.UserContext{}, err
	}

	var uc pipeline.UserContext
	if b, err := feat.Bytes(); err == nil {
		var f features.UserFeatures
		if err := json.Unmarshal(b, &f); err != nil {
			return pipeline.UserContext{}, err
		}
		uc.Features = &f
	}
	members, _ := seen.Result()
	uc.Seen = make(map[int32]struct{}, len(members))
	for _, m := range members {
		if v, err := strconv.ParseInt(m, 10, 32); err == nil {
			uc.Seen[int32(v)] = struct{}{}
		}
	}
	return uc, nil
}
