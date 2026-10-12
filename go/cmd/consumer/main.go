// Command consumer is the real-time feature pipeline: it reads the actions stream through a
// Redis Streams consumer group, folds each action into internal/features, and writes user
// and item features back to Redis for serving.
//
// Exactly-once state: messages are acked only inside the checkpoint transaction (MULTI: state
// blob + last id + XACK), so after a crash the consumer restores the checkpoint and
// re-applies exactly its unacked messages. Feature writes are keyed SETs of absolute values
// (and SADD for the seen set), so re-writing them is harmless.
//
// Freshness: for a sample of messages it logs the lag from the event entering the stream
// (the stream id's timestamp, corrected for Redis/host clock offset) to its features being
// written - i.e. readable by serving.
//
//	go run ./cmd/consumer -freshness ../results/raw/freshness.csv
package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/clock"
	"github.com/ThirteenFrames/recommender_system/go/internal/events"
	"github.com/ThirteenFrames/recommender_system/go/internal/features"
)

type consumer struct {
	rdb      *redis.Client
	name     string
	state    *features.State
	itemTag  []int
	unacked  []string // applied since the last checkpoint
	lastID   string
	offsetMS float64 // Redis clock minus host clock
	fresh    *csv.Writer
	sample   int
	nApplied int
	lags     []float64 // since the last progress log
}

func main() {
	addr := flag.String("redis", "localhost:6379", "Redis address")
	dir := flag.String("artifacts", "../artifacts/serving", "artifacts dir (item tags)")
	name := flag.String("name", "c1", "consumer name within the group")
	batch := flag.Int64("batch", 500, "messages per read")
	every := flag.Duration("checkpoint-every", 5*time.Second, "checkpoint interval")
	freshPath := flag.String("freshness", "", "write sampled freshness lags to this CSV")
	sample := flag.Int("sample", 50, "record the freshness of 1 in N messages")
	reset := flag.Bool("reset", false, "delete the consumer group, checkpoint and features first")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	rdb := redis.NewClient(&redis.Options{Addr: *addr})
	defer rdb.Close()
	if err := rdb.Ping(ctx).Err(); err != nil {
		log.Fatalf("redis %s: %v", *addr, err)
	}

	art, err := artifacts.Load(*dir)
	if err != nil {
		log.Fatal(err)
	}
	itemTag := make([]int, len(art.ItemMeta))
	for i, m := range art.ItemMeta {
		itemTag[i] = m.PrimaryTag()
	}

	c := &consumer{rdb: rdb, name: *name, itemTag: itemTag, sample: max(*sample, 1)}
	if *reset {
		c.reset(ctx)
	}
	c.restore(ctx)
	c.ensureGroup(ctx)
	c.offsetMS = clockOffsetMS(ctx, rdb)
	log.Printf("Redis clock offset %+.1f ms", c.offsetMS)

	if *freshPath != "" {
		f, err := openCSV(*freshPath, []string{"wall_unix_ms", "event_ts", "lag_ms", "batch"})
		if err != nil {
			log.Fatal(err)
		}
		defer f.Close()
		c.fresh = csv.NewWriter(f)
		defer c.fresh.Flush()
	}

	// First drain our own pending messages (delivered before a crash, never checkpointed),
	// then read new ones.
	cursor := "0"
	nPending := 0
	lastCkpt, lastLog := time.Now(), time.Now()
	for ctx.Err() == nil {
		res, err := rdb.XReadGroup(ctx, &redis.XReadGroupArgs{
			Group: features.ConsumerGroup, Consumer: c.name, Streams: []string{events.StreamActions, cursor},
			Count: *batch, Block: time.Second,
		}).Result()
		if err != nil && !errors.Is(err, redis.Nil) {
			if ctx.Err() != nil {
				break
			}
			log.Fatalf("xreadgroup: %v", err)
		}
		var msgs []redis.XMessage
		if len(res) > 0 {
			msgs = res[0].Messages
		}
		replaying := cursor != ">"
		if replaying && len(msgs) == 0 {
			cursor = ">" // pending drained
			log.Printf("re-applied %d pending messages from before the restart; now reading new ones", nPending)
		}
		if len(msgs) > 0 {
			c.process(ctx, msgs, replaying)
			if replaying {
				nPending += len(msgs)
				// Pending entries stay pending until the checkpoint acks them, so reading
				// from "0" again would return (and re-apply) the same batch. Move past it.
				cursor = msgs[len(msgs)-1].ID
			}
		}
		if time.Since(lastCkpt) >= *every {
			c.checkpoint(ctx)
			lastCkpt = time.Now()
		}
		if time.Since(lastLog) >= 5*time.Second {
			c.logProgress(time.Since(lastLog))
			lastLog = time.Now()
		}
	}
	c.checkpoint(context.Background())
	log.Printf("stopped after a final checkpoint")
}

// process applies a batch, writes the features it changed, and records freshness.
func (c *consumer) process(ctx context.Context, msgs []redis.XMessage, replaying bool) {
	dirtyUsers, dirtyItems := map[int64]bool{}, map[int64]bool{}
	seen := map[int64][]any{}
	for _, m := range msgs {
		var a events.Action
		if err := events.Decode(m.Values, &a); err != nil {
			log.Printf("skip %s: %v", m.ID, err)
		} else {
			u, it := c.state.Apply(a)
			if u {
				dirtyUsers[a.UserID] = true
			}
			if it {
				dirtyItems[a.ItemID] = true
			}
			if a.Type == events.ActionPlayTime {
				seen[a.UserID] = append(seen[a.UserID], a.ItemID)
			}
		}
		c.unacked = append(c.unacked, m.ID)
		c.lastID = m.ID
	}
	c.nApplied += len(msgs)

	// Write raw state, not evaluated features: readers evaluate windows at read time with
	// the same code as the offline replay, so a key untouched for an hour isn't stale.
	pipe := c.rdb.Pipeline()
	for id := range dirtyUsers {
		b, _ := json.Marshal(c.state.Users[id])
		pipe.Set(ctx, features.UserKey(id), b, 0)
	}
	for id := range dirtyItems {
		b, _ := json.Marshal(c.state.Items[id])
		pipe.Set(ctx, features.ItemKey(id), b, 0)
	}
	pipe.Set(ctx, features.WatermarkKey, c.state.Watermark, 0)
	for id, items := range seen {
		pipe.SAdd(ctx, features.SeenKey(id), items...)
	}
	if _, err := pipe.Exec(ctx); err != nil && ctx.Err() == nil {
		log.Fatalf("write features: %v", err)
	}

	// Features of this batch are now readable. Replayed pending messages are old, so their
	// lag says nothing about freshness; skip them.
	if replaying {
		return
	}
	now := float64(clock.Now().UnixNano())/1e6 + c.offsetMS
	for i, m := range msgs {
		if (c.nApplied-len(msgs)+i)%c.sample != 0 {
			continue
		}
		ms, err := strconv.ParseInt(strings.SplitN(m.ID, "-", 2)[0], 10, 64)
		if err != nil {
			continue
		}
		lag := now - float64(ms)
		c.lags = append(c.lags, lag)
		if c.fresh != nil {
			var a events.Action
			_ = events.Decode(m.Values, &a)
			c.fresh.Write([]string{strconv.FormatInt(int64(now-c.offsetMS), 10), strconv.FormatInt(a.TS, 10),
				strconv.FormatFloat(lag, 'f', 2, 64), strconv.Itoa(len(msgs))})
		}
	}
}

// checkpoint atomically saves the state, the last id, and acks everything it covers.
func (c *consumer) checkpoint(ctx context.Context) {
	if len(c.unacked) == 0 {
		return
	}
	t := clock.Now()
	blob, err := c.state.Marshal()
	if err != nil {
		log.Fatalf("checkpoint marshal: %v", err)
	}
	_, err = c.rdb.TxPipelined(ctx, func(p redis.Pipeliner) error {
		p.Set(ctx, features.CheckpointKey, blob, 0)
		p.Set(ctx, features.CheckpointOffsetKey, c.lastID, 0)
		for i := 0; i < len(c.unacked); i += 1000 {
			p.XAck(ctx, events.StreamActions, features.ConsumerGroup, c.unacked[i:min(i+1000, len(c.unacked))]...)
		}
		return nil
	})
	if err != nil {
		log.Fatalf("checkpoint: %v", err)
	}
	log.Printf("checkpoint: %d messages acked through %s, state %.1f MB, %v",
		len(c.unacked), c.lastID, float64(len(blob))/1e6, clock.Since(t).Round(time.Millisecond))
	c.unacked = c.unacked[:0]
}

func (c *consumer) restore(ctx context.Context) {
	blob, err := c.rdb.Get(ctx, features.CheckpointKey).Bytes()
	if errors.Is(err, redis.Nil) {
		c.state = features.NewState(features.DefaultConfig, c.itemTag)
		log.Printf("no checkpoint; starting from empty state")
		return
	}
	if err != nil {
		log.Fatalf("read checkpoint: %v", err)
	}
	if c.state, err = features.Unmarshal(blob, c.itemTag); err != nil {
		log.Fatalf("decode checkpoint: %v", err)
	}
	id, _ := c.rdb.Get(ctx, features.CheckpointOffsetKey).Result()
	log.Printf("restored checkpoint through %s: %d users, %d items, watermark %s", id, len(c.state.Users),
		len(c.state.Items), time.UnixMilli(c.state.Watermark).UTC().Format(time.DateTime))
}

func (c *consumer) ensureGroup(ctx context.Context) {
	err := c.rdb.XGroupCreateMkStream(ctx, events.StreamActions, features.ConsumerGroup, "0").Err()
	if err != nil && !strings.Contains(err.Error(), "BUSYGROUP") {
		log.Fatalf("create group: %v", err)
	}
}

func (c *consumer) reset(ctx context.Context) {
	c.rdb.XGroupDestroy(ctx, events.StreamActions, features.ConsumerGroup)
	c.rdb.Del(ctx, features.CheckpointKey, features.CheckpointOffsetKey, features.WatermarkKey)
	n := 0
	for _, pattern := range []string{"feat:*", "seen:*"} {
		iter := c.rdb.Scan(ctx, 0, pattern, 1000).Iterator()
		var keys []string
		for iter.Next(ctx) {
			if keys = append(keys, iter.Val()); len(keys) == 1000 {
				n += len(keys)
				c.rdb.Unlink(ctx, keys...)
				keys = keys[:0]
			}
		}
		if len(keys) > 0 {
			n += len(keys)
			c.rdb.Unlink(ctx, keys...)
		}
	}
	log.Printf("reset: dropped group, checkpoint and %d feature keys", n)
}

func (c *consumer) logProgress(d time.Duration) {
	msg := ""
	if len(c.lags) > 0 {
		sort.Float64s(c.lags)
		msg = " | freshness p50 " + strconv.FormatFloat(c.lags[len(c.lags)/2], 'f', 1, 64) +
			" ms, p99 " + strconv.FormatFloat(c.lags[len(c.lags)*99/100], 'f', 1, 64) + " ms"
	}
	log.Printf("applied %d messages (%.0f/s), watermark %s, %d users%s", c.nApplied,
		float64(c.nApplied)/d.Seconds(), time.UnixMilli(c.state.Watermark).UTC().Format(time.DateTime),
		len(c.state.Users), msg)
	c.nApplied, c.lags = 0, c.lags[:0]
	if c.fresh != nil {
		c.fresh.Flush()
	}
}

// clockOffsetMS estimates Redis's clock minus the host's (Redis runs in a Docker VM whose
// clock can drift), from the fastest of several TIME round trips.
func clockOffsetMS(ctx context.Context, rdb *redis.Client) float64 {
	best, offset := time.Duration(1<<62), 0.0
	for i := 0; i < 20; i++ {
		t0 := clock.Now()
		rt, err := rdb.Time(ctx).Result()
		t1 := clock.Now()
		if err != nil {
			log.Fatalf("redis TIME: %v", err)
		}
		if rtt := t1.Sub(t0); rtt < best {
			best = rtt
			mid := t0.Add(rtt / 2)
			offset = float64(rt.Sub(mid).Nanoseconds()) / 1e6
		}
	}
	return offset
}

func openCSV(path string, header []string) (*os.File, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	w := csv.NewWriter(f)
	w.Write(header)
	w.Flush()
	return f, w.Error()
}
