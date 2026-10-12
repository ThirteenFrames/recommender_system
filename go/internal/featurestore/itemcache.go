package featurestore

import (
	"context"
	"encoding/json"
	"log"
	"sync"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/features"
)

// ItemCache keeps every item's raw feature state in memory, refreshed from Redis in the
// background, so ranking 100 candidates costs no Redis round trip. Measured without it: one
// MGET of 100 raw item states per request (~100-200 KB through Docker Desktop's port
// forwarding) saturated the box at 1,000 req/s.
//
// Evaluation is the same Config.EvalItem as the offline replay, at the request's watermark;
// only the raw state can be up to one refresh interval old (in wall time - during a fast
// replay that is interval x speedup of event time).
type ItemCache struct {
	rdb      *redis.Client
	nItems   int
	interval time.Duration

	mu    sync.RWMutex
	items []*features.Item // by video id; nil = not seen yet
	at    time.Time        // last successful refresh
}

// NewItemCache loads the cache once and refreshes it every interval until ctx ends.
func NewItemCache(ctx context.Context, rdb *redis.Client, nItems int, interval time.Duration) *ItemCache {
	c := &ItemCache{rdb: rdb, nItems: nItems, interval: interval, items: make([]*features.Item, nItems)}
	if err := c.refresh(ctx); err != nil {
		log.Printf("item cache: initial load failed (%v); items read as zero until a refresh succeeds", err)
	}
	go func() {
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				if err := c.refresh(ctx); err != nil && ctx.Err() == nil {
					log.Printf("item cache: refresh failed (%v); serving data from %v ago", err, time.Since(c.loadedAt()).Round(time.Second))
				}
			}
		}
	}()
	return c
}

func (c *ItemCache) refresh(ctx context.Context) error {
	next := make([]*features.Item, c.nItems)
	keys := make([]string, 0, 1000)
	for start := 0; start < c.nItems; start += 1000 {
		keys = keys[:0]
		for id := start; id < min(start+1000, c.nItems); id++ {
			keys = append(keys, features.ItemKey(int64(id)))
		}
		vals, err := c.rdb.MGet(ctx, keys...).Result()
		if err != nil {
			return err
		}
		for i, v := range vals {
			if s, ok := v.(string); ok {
				var it features.Item
				if err := json.Unmarshal([]byte(s), &it); err != nil {
					return err
				}
				next[start+i] = &it
			}
		}
	}
	c.mu.Lock()
	c.items, c.at = next, time.Now()
	c.mu.Unlock()
	return nil
}

func (c *ItemCache) loadedAt() time.Time {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.at
}

// Items evaluates the cached raw state of the candidates as of event time at.
func (c *ItemCache) Items(_ context.Context, ids []int32, at int64) ([]features.ItemFeatures, error) {
	c.mu.RLock()
	items := c.items
	c.mu.RUnlock()
	out := make([]features.ItemFeatures, len(ids))
	for i, id := range ids {
		var it *features.Item
		if int(id) < len(items) {
			it = items[id]
		}
		out[i] = features.DefaultConfig.EvalItem(it, at)
	}
	return out, nil
}
