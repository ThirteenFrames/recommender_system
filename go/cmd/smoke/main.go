// Command smoke checks the environment: it writes one impression to a scratch Redis stream,
// reads it back through a consumer group, acks it and cleans up.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/ThirteenFrames/recommender_system/go/internal/events"
)

func main() {
	addr := flag.String("redis", "localhost:6379", "Redis address")
	flag.Parse()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	rdb := redis.NewClient(&redis.Options{Addr: *addr})
	defer rdb.Close()

	const stream, group = "smoke", "smoke-group"
	defer rdb.Del(context.Background(), stream)

	if err := rdb.Ping(ctx).Err(); err != nil {
		log.Fatalf("ping %s: %v", *addr, err)
	}

	ts := time.Now().UnixMilli()
	values, err := events.Encode(events.Impression{
		RequestID: events.RequestID(0, 5543, ts), UserID: 0, ItemID: 5543, TS: ts,
	})
	if err != nil {
		log.Fatal(err)
	}
	id, err := rdb.XAdd(ctx, &redis.XAddArgs{Stream: stream, Values: values}).Result()
	if err != nil {
		log.Fatalf("xadd: %v", err)
	}
	if err := rdb.XGroupCreate(ctx, stream, group, "0").Err(); err != nil {
		log.Fatalf("xgroup create: %v", err)
	}
	res, err := rdb.XReadGroup(ctx, &redis.XReadGroupArgs{
		Group: group, Consumer: "c1", Streams: []string{stream, ">"}, Count: 1,
	}).Result()
	if err != nil {
		log.Fatalf("xreadgroup: %v", err)
	}
	msg := res[0].Messages[0]
	var imp events.Impression
	if err := events.Decode(msg.Values, &imp); err != nil {
		log.Fatal(err)
	}
	if err := rdb.XAck(ctx, stream, group, msg.ID).Err(); err != nil {
		log.Fatalf("xack: %v", err)
	}
	fmt.Printf("ok: wrote %s, read back %+v, acked\n", id, imp)
}
