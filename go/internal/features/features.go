// Package features computes the real-time user and item features from action events.
//
// It is pure: no Redis, no wall clock. Everything runs on event time, so the online
// consumer (actions from Redis Streams) and the offline replay (the same events straight
// from internal/replay) produce identical features - training/serving parity by construction.
//
// Windows use one-minute buckets: a "5-minute" window is the current minute plus the four
// before it, judged at the time the features are read.
package features

import (
	"math"
	"sort"

	"github.com/ThirteenFrames/recommender_system/go/internal/events"
)

const (
	bucketMS = 60_000    // user windows and item completion velocity
	hourMS   = 3_600_000 // item day window
)

type Config struct {
	LastN          int     // recent items kept per user
	ShortMin       int     // short user window, minutes
	LongMin        int     // long user window, minutes
	ItemMin        int     // item completion-velocity window, minutes
	ItemHours      int     // item quality window (views, like and long-view rates), hours
	TagHalfLifeMin float64 // tag-affinity decay half-life, minutes
}

var DefaultConfig = Config{LastN: 20, ShortMin: 5, LongMin: 60, ItemMin: 15, ItemHours: 24, TagHalfLifeMin: 60}

// Bucket counts one minute of a user's activity.
type Bucket struct {
	Minute                 int64
	Views, Likes, LongView uint32
}

// TagScore is an exponentially decayed count of positive signals, as of AsOf.
type TagScore struct {
	Score float64
	AsOf  int64
}

type User struct {
	Recent  []int64 // most recent last
	Buckets []Bucket
	Tags    map[int]TagScore
	LastTS  int64
}

type Item struct {
	Buckets []Bucket // per minute; LongView counts completions
	Hours   []Bucket // per hour (Bucket.Minute holds the hour index)
	LastTS  int64
}

// State is the complete feature state; exported so checkpoints can serialize it.
type State struct {
	Cfg       Config
	Users     map[int64]*User
	Items     map[int64]*Item
	Watermark int64 // max action ts applied
	itemTag   []int // primary tag per video id, -1 for none
}

func NewState(cfg Config, itemTag []int) *State {
	return &State{Cfg: cfg, Users: map[int64]*User{}, Items: map[int64]*Item{}, itemTag: itemTag}
}

// SetItemTags attaches item metadata after restoring a checkpoint.
func (s *State) SetItemTags(itemTag []int) { s.itemTag = itemTag }

// Apply folds one action into the state. It returns whether user or item features changed.
func (s *State) Apply(a events.Action) (userChanged, itemChanged bool) {
	s.Watermark = max(s.Watermark, a.TS)
	minute := a.TS / bucketMS
	switch a.Type {
	case events.ActionPlayTime:
		u := s.user(a.UserID)
		u.Recent = append(u.Recent, a.ItemID)
		if len(u.Recent) > s.Cfg.LastN {
			u.Recent = u.Recent[len(u.Recent)-s.Cfg.LastN:]
		}
		s.bump(&u.Buckets, minute, s.Cfg.LongMin).Views++
		u.LastTS = max(u.LastTS, a.TS)
		it := s.item(a.ItemID)
		s.bump(&it.Hours, a.TS/hourMS, s.Cfg.ItemHours).Views++
		it.LastTS = max(it.LastTS, a.TS)
		return true, true
	case events.ActionLike, events.ActionLongView:
		if a.Value != 1 {
			return false, false
		}
		u := s.user(a.UserID)
		b := s.bump(&u.Buckets, minute, s.Cfg.LongMin)
		it := s.item(a.ItemID)
		h := s.bump(&it.Hours, a.TS/hourMS, s.Cfg.ItemHours)
		if a.Type == events.ActionLike {
			b.Likes++
			h.Likes++
		} else {
			b.LongView++
			h.LongView++
			s.bump(&it.Buckets, minute, s.Cfg.ItemMin).LongView++
		}
		it.LastTS = max(it.LastTS, a.TS)
		itemChanged = true
		if tag := s.tagOf(a.ItemID); tag >= 0 {
			ts := u.Tags[tag]
			u.Tags[tag] = TagScore{Score: s.Cfg.decay(ts, a.TS) + 1, AsOf: a.TS}
		}
		u.LastTS = max(u.LastTS, a.TS)
		return true, itemChanged
	}
	return false, false
}

// UserFeatures is what serving reads, and what the offline replay snapshots per impression.
type UserFeatures struct {
	Recent         []int64         `json:"recent"`
	Views5m        uint32          `json:"views_5m"`
	Views1h        uint32          `json:"views_1h"`
	LikeRate5m     float64         `json:"like_rate_5m"`
	LikeRate1h     float64         `json:"like_rate_1h"`
	LongViewRate5m float64         `json:"long_view_rate_5m"`
	LongViewRate1h float64         `json:"long_view_rate_1h"`
	TagAffinity    map[int]float64 `json:"tag_affinity"` // decayed to AsOf; tiny scores dropped
	AsOf           int64           `json:"as_of"`        // event time the features describe
}

type ItemFeatures struct {
	Completions15m  uint32  `json:"completions_15m"`
	Views24h        uint32  `json:"views_24h"`
	LikeRate24h     float64 `json:"like_rate_24h"`
	LongViewRate24h float64 `json:"long_view_rate_24h"`
	AsOf            int64   `json:"as_of"`
}

// User returns user features as of event time at.
func (s *State) User(id, at int64) UserFeatures { return s.Cfg.EvalUser(s.Users[id], at) }

// Item returns item features as of event time at.
func (s *State) Item(id, at int64) ItemFeatures { return s.Cfg.EvalItem(s.Items[id], at) }

// EvalUser evaluates a user's raw state as of event time at. The offline replay and the
// server (reading raw state from Redis) both call this, so windows are always judged at
// read time the same way. u may be nil (unknown user).
func (c Config) EvalUser(u *User, at int64) UserFeatures {
	f := UserFeatures{AsOf: at, TagAffinity: map[int]float64{}}
	if u == nil {
		return f
	}
	f.Recent = append([]int64(nil), u.Recent...)
	minute := at / bucketMS
	var short, long Bucket
	for _, b := range u.Buckets {
		if b.Minute > minute {
			continue // newer than the read time (offline snapshots read the past)
		}
		if b.Minute > minute-int64(c.LongMin) {
			long.Views, long.Likes, long.LongView = long.Views+b.Views, long.Likes+b.Likes, long.LongView+b.LongView
		}
		if b.Minute > minute-int64(c.ShortMin) {
			short.Views, short.Likes, short.LongView = short.Views+b.Views, short.Likes+b.Likes, short.LongView+b.LongView
		}
	}
	f.Views5m, f.Views1h = short.Views, long.Views
	f.LikeRate5m, f.LongViewRate5m = rate(short.Likes, short.Views), rate(short.LongView, short.Views)
	f.LikeRate1h, f.LongViewRate1h = rate(long.Likes, long.Views), rate(long.LongView, long.Views)
	for tag, ts := range u.Tags {
		if v := c.decay(ts, at); v >= 0.01 {
			f.TagAffinity[tag] = math.Round(v*1e4) / 1e4
		}
	}
	return f
}

// EvalItem evaluates an item's raw state as of event time at; it may be nil.
func (c Config) EvalItem(it *Item, at int64) ItemFeatures {
	f := ItemFeatures{AsOf: at}
	if it == nil {
		return f
	}
	minute := at / bucketMS
	for _, b := range it.Buckets {
		if b.Minute <= minute && b.Minute > minute-int64(c.ItemMin) {
			f.Completions15m += b.LongView
		}
	}
	hour := at / hourMS
	var day Bucket
	for _, b := range it.Hours {
		if b.Minute <= hour && b.Minute > hour-int64(c.ItemHours) {
			day.Views, day.Likes, day.LongView = day.Views+b.Views, day.Likes+b.Likes, day.LongView+b.LongView
		}
	}
	f.Views24h = day.Views
	f.LikeRate24h, f.LongViewRate24h = rate(day.Likes, day.Views), rate(day.LongView, day.Views)
	return f
}

// UserIDs returns user ids in ascending order (for deterministic iteration in tests/tools).
func (s *State) UserIDs() []int64 {
	ids := make([]int64, 0, len(s.Users))
	for id := range s.Users {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}

func rate(num, den uint32) float64 {
	if den == 0 {
		return 0
	}
	return float64(num) / float64(den)
}

func (c Config) decay(ts TagScore, at int64) float64 {
	if ts.Score == 0 {
		return 0
	}
	dtMin := float64(at-ts.AsOf) / 60_000
	if dtMin <= 0 {
		return ts.Score
	}
	return ts.Score * math.Exp2(-dtMin/c.TagHalfLifeMin)
}

func (s *State) tagOf(item int64) int {
	if item < 0 || int(item) >= len(s.itemTag) {
		return -1
	}
	return s.itemTag[item]
}

func (s *State) user(id int64) *User {
	u, ok := s.Users[id]
	if !ok {
		u = &User{Tags: map[int]TagScore{}}
		s.Users[id] = u
	}
	return u
}

func (s *State) item(id int64) *Item {
	it, ok := s.Items[id]
	if !ok {
		it = &Item{}
		s.Items[id] = it
	}
	return it
}

// bump returns the bucket for minute, creating it, and drops buckets older than keepMin
// minutes before it. Buckets stay sorted by minute; events arrive in near time order.
func (s *State) bump(buckets *[]Bucket, minute int64, keepMin int) *Bucket {
	bs := *buckets
	cut := 0
	for cut < len(bs) && bs[cut].Minute <= minute-int64(keepMin) {
		cut++
	}
	bs = bs[cut:]
	i := sort.Search(len(bs), func(i int) bool { return bs[i].Minute >= minute })
	if i == len(bs) || bs[i].Minute != minute {
		bs = append(bs, Bucket{})
		copy(bs[i+1:], bs[i:])
		bs[i] = Bucket{Minute: minute}
	}
	*buckets = bs
	return &bs[i]
}
