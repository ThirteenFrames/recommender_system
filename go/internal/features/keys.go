package features

import "strconv"

// Redis keys shared by the consumer (writer) and the server (reader).
const (
	CheckpointKey       = "ckpt:features"         // gob-encoded State
	CheckpointOffsetKey = "ckpt:features:last_id" // last stream id folded into the checkpoint
	ConsumerGroup       = "features"
)

// UserKey holds the JSON UserFeatures for a user.
func UserKey(id int64) string { return "feat:user:" + strconv.FormatInt(id, 10) }

// ItemKey holds the JSON ItemFeatures for an item.
func ItemKey(id int64) string { return "feat:item:" + strconv.FormatInt(id, 10) }

// SeenKey is a set of every video the user has watched (for serving's seen-filter).
func SeenKey(id int64) string { return "seen:" + strconv.FormatInt(id, 10) }
