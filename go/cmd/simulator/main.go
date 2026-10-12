// Command simulator replays KuaiRand views into Redis Streams as impression and action events.
//
// Events are emitted in event-time order (internal/replay): the impression at T, actions at
// T + min(play_time, 30 s) - the delays are simulated. With -speedup S, one second of wall
// time covers S seconds of event time (3600: an hour per second, the 30-day log in ~12 min);
// -speedup 0 replays as fast as Redis accepts. Streams are trimmed to about -maxlen entries.
//
//	go run ./cmd/simulator -speedup 3600 -from 2022-04-22 -reset
package main

import (
	"context"
	"flag"
	"io"
	"log"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/clock"
	"github.com/ThirteenFrames/recommender_system/go/internal/events"
	"github.com/ThirteenFrames/recommender_system/go/internal/replay"
)

func main() {
	path := flag.String("replay", "../data/processed/replay.csv", "replay file from python/scripts/export_replay.py")
	addr := flag.String("redis", "localhost:6379", "Redis address")
	speedup := flag.Float64("speedup", 3600, "event-time seconds per wall second; 0 = as fast as possible")
	from := flag.String("from", "", "first event date to emit (YYYY-MM-DD, event time), inclusive")
	to := flag.String("to", "", "stop at this event date (YYYY-MM-DD), exclusive")
	maxLen := flag.Int64("maxlen", 2_000_000, "approximate max entries kept per stream")
	batch := flag.Int("batch", 500, "XADDs per pipeline round trip")
	reset := flag.Bool("reset", false, "delete the streams before replaying")
	flag.Parse()

	fromTS, toTS := parseDate(*from, 0), parseDate(*to, 1<<62)
	ctx := context.Background()
	rdb := redis.NewClient(&redis.Options{Addr: *addr})
	defer rdb.Close()
	if err := rdb.Ping(ctx).Err(); err != nil {
		log.Fatalf("redis %s: %v", *addr, err)
	}
	if *reset {
		if err := rdb.Del(ctx, events.StreamImpressions, events.StreamActions).Err(); err != nil {
			log.Fatal(err)
		}
		log.Printf("deleted streams %s, %s", events.StreamImpressions, events.StreamActions)
	}

	r, err := replay.Open(*path)
	if err != nil {
		log.Fatal(err)
	}
	defer r.Close()
	stream := replay.NewStream(r)

	pipe := rdb.Pipeline()
	queued := 0
	flush := func() {
		if queued == 0 {
			return
		}
		if _, err := pipe.Exec(ctx); err != nil {
			log.Fatalf("xadd: %v", err)
		}
		queued = 0
	}

	var (
		nImp, nAct  int
		simStart    int64 = -1
		wallStart   time.Time
		lastLog     = time.Now()
		lastSim     int64
		maxBehindMS float64
	)
	for {
		e, err := stream.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		if e.EmitTS < fromTS {
			continue
		}
		if e.EmitTS >= toTS {
			break
		}
		if simStart < 0 {
			simStart, wallStart = e.EmitTS, clock.Now()
		}
		if *speedup > 0 {
			target := wallStart.Add(time.Duration(float64(e.EmitTS-simStart) / *speedup * float64(time.Millisecond)))
			if wait := target.Sub(clock.Now()); wait > time.Millisecond {
				flush()
				time.Sleep(wait)
			} else if wait < 0 {
				maxBehindMS = max(maxBehindMS, float64(-wait)/1e6)
			}
		}

		var streamName string
		var payload any
		if e.Impression != nil {
			streamName, payload = events.StreamImpressions, e.Impression
			nImp++
		} else {
			streamName, payload = events.StreamActions, e.Action
			nAct++
		}
		values, err := events.Encode(payload)
		if err != nil {
			log.Fatal(err)
		}
		pipe.XAdd(ctx, &redis.XAddArgs{Stream: streamName, MaxLen: *maxLen, Approx: true, Values: values})
		if queued++; queued >= *batch {
			flush()
		}
		lastSim = e.EmitTS

		if time.Since(lastLog) >= 5*time.Second {
			lastLog = time.Now()
			log.Printf("event time %s | %d impressions, %d actions | %.0f events/s | max %.0f ms behind schedule",
				time.UnixMilli(lastSim).UTC().Format("2006-01-02 15:04"), nImp, nAct,
				float64(nImp+nAct)/clock.Since(wallStart).Seconds(), maxBehindMS)
		}
	}
	flush()
	log.Printf("done: %d impressions, %d actions up to %s in %v", nImp, nAct,
		time.UnixMilli(lastSim).UTC().Format("2006-01-02 15:04"), clock.Since(wallStart).Round(time.Millisecond))
}

// parseDate returns the Unix ms of midnight UTC on date, or def if date is empty.
func parseDate(date string, def int64) int64 {
	if date == "" {
		return def
	}
	t, err := time.Parse("2006-01-02", date)
	if err != nil {
		log.Fatalf("bad date %q: %v", date, err)
	}
	return t.UnixMilli()
}
