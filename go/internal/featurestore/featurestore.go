// Package featurestore reads the real-time features cmd/consumer writes to Redis.
package featurestore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/features"
	"github.com/ThirteenFrames/recommender_system/go/internal/pipeline"
)

type Redis struct{ rdb *redis.Client }

func NewRedis(rdb *redis.Client) *Redis { return &Redis{rdb: rdb} }

// Items reads the candidates' raw item state in one MGET and evaluates it as of event time
// at; items the consumer has not seen yet get zero features (as in the offline replay).
func (r *Redis) Items(ctx context.Context, ids []int32, at int64) ([]features.ItemFeatures, error) {
	keys := make([]string, len(ids))
	for i, id := range ids {
		keys[i] = features.ItemKey(int64(id))
	}
	vals, err := r.rdb.MGet(ctx, keys...).Result()
	if err != nil {
		return nil, err
	}
	out := make([]features.ItemFeatures, len(ids))
	for i, v := range vals {
		var it *features.Item
		if s, ok := v.(string); ok {
			it = &features.Item{}
			if err := json.Unmarshal([]byte(s), it); err != nil {
				return nil, err
			}
		}
		out[i] = features.DefaultConfig.EvalItem(it, at)
	}
	return out, nil
}

// Fetch reads the user's raw state, seen set and the stream watermark in one pipelined round
// trip, and evaluates the features at the watermark. A user the consumer has not seen yet
// gets zero features, not an error.
func (r *Redis) Fetch(ctx context.Context, userID int) (pipeline.UserContext, error) {
	id := int64(userID)
	pipe := r.rdb.Pipeline()
	feat := pipe.Get(ctx, features.UserKey(id))
	seen := pipe.SMembers(ctx, features.SeenKey(id))
	wm := pipe.Get(ctx, features.WatermarkKey)
	if _, err := pipe.Exec(ctx); err != nil && !errors.Is(err, redis.Nil) {
		return pipeline.UserContext{}, err
	}

	var uc pipeline.UserContext
	var err error
	if uc.AsOf, err = wm.Int64(); err != nil || uc.AsOf <= 0 {
		// Without the watermark every window would be judged at time 0 and read as zero.
		return pipeline.UserContext{}, fmt.Errorf("featurestore: no valid %s (is the consumer running?): %v",
			features.WatermarkKey, err)
	}
	var u *features.User
	if b, err := feat.Bytes(); err == nil {
		u = &features.User{}
		if err := json.Unmarshal(b, u); err != nil {
			return pipeline.UserContext{}, err
		}
	}
	f := features.DefaultConfig.EvalUser(u, uc.AsOf)
	uc.Features = &f
	members, _ := seen.Result()
	uc.Seen = make(map[int32]struct{}, len(members))
	for _, m := range members {
		if v, err := strconv.ParseInt(m, 10, 32); err == nil {
			uc.Seen[int32(v)] = struct{}{}
		}
	}
	return uc, nil
}
