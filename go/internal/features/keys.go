package features

import "strconv"

// Redis keys shared by the consumer (writer) and the server (reader).
const (
	CheckpointKey       = "ckpt:features"         // gob-encoded State
	CheckpointOffsetKey = "ckpt:features:last_id" // last stream id folded into the checkpoint
	ConsumerGroup       = "features"
	WatermarkKey        = "features:watermark" // event time of the latest applied action
)

// UserKey holds the user's raw state (JSON User); readers evaluate it with Config.EvalUser
// at the current watermark, exactly as the offline replay does.
func UserKey(id int64) string { return "feat:user:" + strconv.FormatInt(id, 10) }

// ItemKey holds the item's raw state (JSON Item), evaluated with Config.EvalItem.
func ItemKey(id int64) string { return "feat:item:" + strconv.FormatInt(id, 10) }

// SeenKey is a set of every video the user has watched (for serving's seen-filter).
func SeenKey(id int64) string { return "seen:" + strconv.FormatInt(id, 10) }
