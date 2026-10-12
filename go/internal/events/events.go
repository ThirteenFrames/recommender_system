// Package events defines the fixed event schemas shared by every online component.
//
// Events travel through Redis Streams as a single field, FieldData, holding the JSON
// encoding. Timestamps are event time in Unix milliseconds (KuaiRand's time_ms), not the
// time the event was written to the stream.
package events

import (
	"encoding/json"
	"fmt"
)

// Stream names.
const (
	StreamImpressions     = "impressions"
	StreamActions         = "actions"
	StreamTrainingSamples = "training-samples"
)

// FieldData is the stream entry field that holds the JSON-encoded event.
const FieldData = "data"

// Impression is emitted when an item is shown to a user.
type Impression struct {
	RequestID string `json:"request_id"`
	UserID    int64  `json:"user_id"`
	ItemID    int64  `json:"item_id"`
	TS        int64  `json:"ts"`
}

// Action is a user reaction to an impression, joined to it by RequestID.
type Action struct {
	RequestID string     `json:"request_id"`
	UserID    int64      `json:"user_id"`
	ItemID    int64      `json:"item_id"`
	Type      ActionType `json:"type"`
	Value     float64    `json:"value"`
	TS        int64      `json:"ts"`
}

// ActionType names a reaction. Binary reactions are only emitted when they happened, with
// Value 1. PlayTime is emitted for every view, with Value = play time in milliseconds.
type ActionType string

const (
	ActionClick        ActionType = "click"
	ActionLike         ActionType = "like"
	ActionFollow       ActionType = "follow"
	ActionComment      ActionType = "comment"
	ActionForward      ActionType = "forward"
	ActionHate         ActionType = "hate"
	ActionLongView     ActionType = "long_view"
	ActionProfileEnter ActionType = "profile_enter"
	ActionPlayTime     ActionType = "play_time"
)

// RequestID derives a deterministic request id for a logged view. KuaiRand has no request
// ids; (user, item, ts) identifies a view after deduplication, and determinism keeps replays
// idempotent.
func RequestID(userID, itemID, ts int64) string {
	return fmt.Sprintf("%d-%d-%d", userID, itemID, ts)
}

// Encode returns the stream entry values for an event.
func Encode(v any) (map[string]any, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return map[string]any{FieldData: string(b)}, nil
}

// Decode parses a stream entry's values into an event.
func Decode(values map[string]any, v any) error {
	s, ok := values[FieldData].(string)
	if !ok {
		return fmt.Errorf("events: entry has no %q string field", FieldData)
	}
	return json.Unmarshal([]byte(s), v)
}
