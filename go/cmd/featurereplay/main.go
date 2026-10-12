// Command featurereplay runs the feature code offline over the replay file - the same event
// sequence (internal/replay) and the same feature code (internal/features) as the online
// consumer, without Redis. This is how training features are made: never by separate
// pandas code.
//
//	-out FILE   write one row per impression: the features serving would have read at that
//	            moment (all earlier actions applied; zero freshness lag) plus the label
//	            from the one Go label rule. Training data for the ranker.
//	-verify     compare against the online consumer's checkpointed state in Redis, user by
//	            user, after replaying the same events (everything up to the checkpoint's
//	            watermark). Any double-counted or lost message shows up as a mismatch.
//
//	go run ./cmd/featurereplay -out ../data/processed/features.csv
//	go run ./cmd/featurereplay -verify -to 2022-04-12
package main

import (
	"context"
	"encoding/csv"
	"flag"
	"io"
	"log"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/events"
	"github.com/ThirteenFrames/recommender_system/go/internal/features"
	"github.com/ThirteenFrames/recommender_system/go/internal/replay"
)

var header = []string{"request_id", "user_id", "item_id", "ts", "log", "split", "label",
	"views_5m", "views_1h", "like_rate_5m", "like_rate_1h", "long_view_rate_5m", "long_view_rate_1h",
	"recent_len", "tag_affinity", "item_completions_15m"}

func main() {
	path := flag.String("replay", "../data/processed/replay.csv", "replay file")
	dir := flag.String("artifacts", "../artifacts/serving", "artifacts dir (item tags)")
	to := flag.String("to", "", "stop before this event date (YYYY-MM-DD)")
	out := flag.String("out", "", "write per-impression feature snapshots to this CSV")
	verify := flag.Bool("verify", false, "compare with the consumer checkpoint in Redis")
	addr := flag.String("redis", "localhost:6379", "Redis address (for -verify)")
	flag.Parse()

	art, err := artifacts.Load(*dir)
	if err != nil {
		log.Fatal(err)
	}
	itemTag := make([]int, len(art.ItemMeta))
	for i, m := range art.ItemMeta {
		itemTag[i] = m.PrimaryTag()
	}

	var ckpt *features.State
	stopTS := int64(1 << 62)
	if *to != "" {
		t, err := time.Parse("2006-01-02", *to)
		if err != nil {
			log.Fatal(err)
		}
		stopTS = t.UnixMilli()
	}
	if *verify {
		rdb := redis.NewClient(&redis.Options{Addr: *addr})
		blob, err := rdb.Get(context.Background(), features.CheckpointKey).Bytes()
		if err != nil {
			log.Fatalf("read checkpoint: %v", err)
		}
		if ckpt, err = features.Unmarshal(blob, itemTag); err != nil {
			log.Fatal(err)
		}
		rdb.Close()
		log.Printf("checkpoint: %d users, watermark %s", len(ckpt.Users), time.UnixMilli(ckpt.Watermark).UTC().Format(time.DateTime))
	}

	var w *csv.Writer
	if *out != "" {
		if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
			log.Fatal(err)
		}
		f, err := os.Create(*out)
		if err != nil {
			log.Fatal(err)
		}
		defer f.Close()
		w = csv.NewWriter(f)
		defer w.Flush()
		w.Write(header)
	}

	r, err := replay.Open(*path)
	if err != nil {
		log.Fatal(err)
	}
	defer r.Close()
	stream := replay.NewStream(r)
	state := features.NewState(features.DefaultConfig, itemTag)
	start, nImp, nAct := time.Now(), 0, 0
	f64 := func(v float64) string { return strconv.FormatFloat(v, 'f', 4, 64) }
	for {
		e, err := stream.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		if e.EmitTS >= stopTS {
			break
		}
		if e.Action != nil {
			state.Apply(*e.Action)
			nAct++
			continue
		}
		nImp++
		if w == nil {
			continue
		}
		imp := e.Impression
		_, acts := replay.Split(*e.View)
		label := "0"
		if events.IsPositive(acts) {
			label = "1"
		}
		u, it := state.User(imp.UserID, imp.TS), state.Item(imp.ItemID, imp.TS)
		tag := -1
		if int(imp.ItemID) < len(itemTag) {
			tag = itemTag[imp.ItemID]
		}
		w.Write([]string{imp.RequestID, strconv.FormatInt(imp.UserID, 10), strconv.FormatInt(imp.ItemID, 10),
			strconv.FormatInt(imp.TS, 10), e.View.Log, e.View.Split, label,
			strconv.FormatUint(uint64(u.Views5m), 10), strconv.FormatUint(uint64(u.Views1h), 10),
			f64(u.LikeRate5m), f64(u.LikeRate1h), f64(u.LongViewRate5m), f64(u.LongViewRate1h),
			strconv.Itoa(len(u.Recent)), f64(u.TagAffinity[tag]), strconv.FormatUint(uint64(it.Completions15m), 10)})
		if nImp%500_000 == 0 {
			log.Printf("%d impressions, event time %s", nImp, time.UnixMilli(imp.TS).UTC().Format(time.DateTime))
		}
	}
	log.Printf("replayed %d impressions, %d actions in %v", nImp, nAct, time.Since(start).Round(time.Millisecond))

	if ckpt != nil {
		compare(state, ckpt)
	}
}

// compare checks every user's and item's features, both evaluated at the checkpoint watermark.
func compare(offline, online *features.State) {
	at := online.Watermark
	if offline.Watermark != at {
		log.Printf("WARNING: offline watermark %d != checkpoint watermark %d; replay a matching range (-to)", offline.Watermark, at)
	}
	mismatch := 0
	ids := map[int64]bool{}
	for id := range offline.Users {
		ids[id] = true
	}
	for id := range online.Users {
		ids[id] = true
	}
	for id := range ids {
		a, b := offline.User(id, at), online.User(id, at)
		if !reflect.DeepEqual(a, b) {
			if mismatch++; mismatch <= 5 {
				log.Printf("user %d differs:\n  offline %+v\n  online  %+v", id, a, b)
			}
		}
	}
	items := 0
	for id := range offline.Items {
		if offline.Item(id, at) != online.Item(id, at) {
			items++
		}
	}
	for id := range online.Items {
		if _, ok := offline.Items[id]; !ok {
			items++
		}
	}
	if mismatch == 0 && items == 0 {
		log.Printf("PARITY OK: %d users and %d items identical to the online consumer's checkpoint", len(ids), len(offline.Items))
		return
	}
	log.Fatalf("PARITY FAILED: %d of %d users and %d items differ", mismatch, len(ids), items)
}
