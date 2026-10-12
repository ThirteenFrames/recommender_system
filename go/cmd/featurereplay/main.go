// Command featurereplay runs the feature code offline over the replay file - the same event
// sequence (internal/replay) and the same feature code (internal/features) as the online
// consumer, without Redis. This is how training features are made: never by separate
// pandas code.
//
//	-out FILE   write one row per impression: the features serving would have read at that
//	            moment (all earlier actions applied; zero freshness lag) plus the label
//	            from the one Go label rule. Training data for the ranker.
//	-verify     compare against what the online side holds, after replaying the same events
//	            (everything up to the checkpoint's watermark): (1) the consumer's checkpointed
//	            state, (2) the feature keys serving reads, evaluated at the watermark exactly as
//	            the server does. Any double-counted, lost or stale write shows up as a mismatch.
//
//	go run ./cmd/featurereplay -out ../data/processed/features.csv
//	go run ./cmd/featurereplay -verify -to 2022-04-12
package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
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
	"github.com/ThirteenFrames/recommender_system/go/internal/ranking"
	"github.com/ThirteenFrames/recommender_system/go/internal/replay"
)

// header: identifiers and the label, then the ranker's inputs exactly as serving builds them.
var header = append([]string{"request_id", "user_id", "item_id", "ts", "log", "split", "label"}, ranking.FeatureNames...)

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
	var rdb *redis.Client
	stopTS := int64(1 << 62)
	if *to != "" {
		t, err := time.Parse("2006-01-02", *to)
		if err != nil {
			log.Fatal(err)
		}
		stopTS = t.UnixMilli()
	}
	if *verify {
		rdb = redis.NewClient(&redis.Options{Addr: *addr})
		blob, err := rdb.Get(context.Background(), features.CheckpointKey).Bytes()
		if err != nil {
			log.Fatalf("read checkpoint: %v", err)
		}
		if ckpt, err = features.Unmarshal(blob, itemTag); err != nil {
			log.Fatal(err)
		}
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
		row := []string{imp.RequestID, strconv.FormatInt(imp.UserID, 10), strconv.FormatInt(imp.ItemID, 10),
			strconv.FormatInt(imp.TS, 10), e.View.Log, e.View.Split, label}
		var meta artifacts.ItemMeta // unknown video: no tags, unknown duration (as serving would see it)
		if imp.ItemID >= 0 && int(imp.ItemID) < len(art.ItemMeta) {
			meta = art.ItemMeta[imp.ItemID]
		}
		for _, v := range ranking.Vector(&u, it, meta) {
			row = append(row, strconv.FormatFloat(v, 'g', -1, 64)) // full precision: Python sees serving's exact values
		}
		w.Write(row)
		if nImp%500_000 == 0 {
			log.Printf("%d impressions, event time %s", nImp, time.UnixMilli(imp.TS).UTC().Format(time.DateTime))
		}
	}
	log.Printf("replayed %d impressions, %d actions in %v", nImp, nAct, time.Since(start).Round(time.Millisecond))

	if ckpt != nil {
		compare(state, ckpt)
		compareServing(state, ckpt.Watermark, rdb)
	}
}

// compareServing reads every feature key the server reads and evaluates it the way the
// server does (features.Config.EvalUser/EvalItem at the watermark).
func compareServing(offline *features.State, at int64, rdb *redis.Client) {
	ctx := context.Background()
	defer rdb.Close()
	// The consumer writes keys every batch but checkpoints every few seconds, so the keys
	// can be ahead of the checkpoint (consumer still running, or killed between checkpoints).
	// Comparing them at the checkpoint's watermark would then report false mismatches.
	pending, err := rdb.XPending(ctx, events.StreamActions, features.ConsumerGroup).Result()
	if err != nil {
		log.Fatalf("xpending: %v", err)
	}
	served, err := rdb.Get(ctx, features.WatermarkKey).Int64()
	if err != nil {
		log.Fatalf("read %s: %v", features.WatermarkKey, err)
	}
	if pending.Count > 0 || served != at {
		log.Fatalf("SERVING PARITY NOT CHECKED: keys are ahead of the checkpoint (%d unacked messages, served "+
			"watermark %d vs checkpoint %d). Let the consumer idle until its next checkpoint, stop it, and rerun.",
			pending.Count, served, at)
	}
	cfg := features.DefaultConfig
	users, items := offline.UserIDs(), make([]int64, 0, len(offline.Items))
	for id := range offline.Items {
		items = append(items, id)
	}
	bad := 0
	check := func(keys []string, eval func(i int, raw string) bool) {
		for start := 0; start < len(keys); start += 1000 {
			chunk := keys[start:min(start+1000, len(keys))]
			vals, err := rdb.MGet(ctx, chunk...).Result()
			if err != nil {
				log.Fatal(err)
			}
			for i, v := range vals {
				raw, _ := v.(string)
				if !eval(start+i, raw) {
					if bad++; bad <= 5 {
						log.Printf("serving key %s differs from offline", chunk[i])
					}
				}
			}
		}
	}
	ukeys := make([]string, len(users))
	for i, id := range users {
		ukeys[i] = features.UserKey(id)
	}
	check(ukeys, func(i int, raw string) bool {
		var u features.User
		if json.Unmarshal([]byte(raw), &u) != nil {
			return false
		}
		return reflect.DeepEqual(cfg.EvalUser(&u, at), offline.User(users[i], at))
	})
	ikeys := make([]string, len(items))
	for i, id := range items {
		ikeys[i] = features.ItemKey(id)
	}
	check(ikeys, func(i int, raw string) bool {
		var it features.Item
		if json.Unmarshal([]byte(raw), &it) != nil {
			return false
		}
		return cfg.EvalItem(&it, at) == offline.Item(items[i], at)
	})
	if bad > 0 {
		log.Fatalf("SERVING PARITY FAILED: %d of %d feature keys differ", bad, len(ukeys)+len(ikeys))
	}
	log.Printf("SERVING PARITY OK: %d user and %d item keys, evaluated as the server does, match offline", len(ukeys), len(ikeys))
}

// compare checks every user's and item's features, both evaluated at the checkpoint watermark.
func compare(offline, online *features.State) {
	at := online.Watermark
	if offline.Watermark != at {
		// Different events on each side: any "mismatch" would be a false alarm, not a bug.
		log.Fatalf("PARITY NOT CHECKED: the offline replay and the checkpoint cover different events (watermark %s vs %s). "+
			"Replay the same range with -to, and verify only after the consumer has checkpointed everything it applied.",
			time.UnixMilli(offline.Watermark).UTC().Format(time.DateTime), time.UnixMilli(at).UTC().Format(time.DateTime))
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
