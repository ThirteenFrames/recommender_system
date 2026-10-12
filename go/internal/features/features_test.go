package features

import (
	"bytes"
	"encoding/gob"
	"math"
	"strings"
	"testing"

	"github.com/ThirteenFrames/recommender_system/go/internal/events"
)

const minMS = 60_000

func act(user, item int64, typ events.ActionType, ts int64) events.Action {
	v := 1.0
	if typ == events.ActionPlayTime {
		v = 10_000
	}
	return events.Action{UserID: user, ItemID: item, Type: typ, Value: v, TS: ts}
}

func TestWindowsAndRates(t *testing.T) {
	s := NewState(DefaultConfig, []int{7, 7, 8})
	// Minute 0: 2 views, 1 like. Minute 10: 2 views, 1 long view of item 2.
	s.Apply(act(1, 0, events.ActionPlayTime, 0))
	s.Apply(act(1, 1, events.ActionPlayTime, 1000))
	s.Apply(act(1, 1, events.ActionLike, 1000))
	s.Apply(act(1, 2, events.ActionPlayTime, 10*minMS))
	s.Apply(act(1, 0, events.ActionPlayTime, 10*minMS+1))
	s.Apply(act(1, 2, events.ActionLongView, 10*minMS+1))

	f := s.User(1, 10*minMS+5)
	if f.Views5m != 2 || f.Views1h != 4 {
		t.Fatalf("views 5m/1h = %d/%d, want 2/4", f.Views5m, f.Views1h)
	}
	if f.LikeRate5m != 0 || f.LikeRate1h != 0.25 || f.LongViewRate5m != 0.5 || f.LongViewRate1h != 0.25 {
		t.Fatalf("rates %+v", f)
	}
	if got := f.Recent; len(got) != 4 || got[3] != 0 || got[2] != 2 {
		t.Fatalf("recent %v", got)
	}
	// At minute 75 the 1h window is minutes 16-75: both active minutes have dropped out.
	if f := s.User(1, 75*minMS); f.Views1h != 0 || f.LikeRate1h != 0 {
		t.Fatalf("after an hour: %+v", f)
	}
	if it := s.Item(2, 10*minMS+5); it.Completions15m != 1 {
		t.Fatalf("item 2 completions %d", it.Completions15m)
	}
	if it := s.Item(2, 26*minMS); it.Completions15m != 0 {
		t.Fatalf("item 2 completions after 15m %d", it.Completions15m)
	}
}

func TestTagAffinityDecaysWithHalfLife(t *testing.T) {
	s := NewState(DefaultConfig, []int{7, 8})
	s.Apply(act(1, 0, events.ActionLike, 0))
	s.Apply(act(1, 0, events.ActionLongView, 0)) // like + long view: two positive signals
	s.Apply(act(1, 1, events.ActionLike, 0))
	f := s.User(1, 60*minMS) // one half-life later
	if math.Abs(f.TagAffinity[7]-1.0) > 1e-9 || math.Abs(f.TagAffinity[8]-0.5) > 1e-9 {
		t.Fatalf("tag affinity %v, want 7:1 8:0.5", f.TagAffinity)
	}
}

func TestRecentKeepsLastN(t *testing.T) {
	cfg := DefaultConfig
	cfg.LastN = 3
	s := NewState(cfg, nil)
	for i := int64(0); i < 5; i++ {
		s.Apply(act(1, i, events.ActionPlayTime, i))
	}
	if got := s.User(1, 10).Recent; len(got) != 3 || got[0] != 2 || got[2] != 4 {
		t.Fatalf("recent %v, want [2 3 4]", got)
	}
}

func TestReadingThePastIgnoresNewerBuckets(t *testing.T) {
	s := NewState(DefaultConfig, nil)
	s.Apply(act(1, 0, events.ActionPlayTime, 0))
	s.Apply(act(1, 0, events.ActionPlayTime, 3*minMS))
	if f := s.User(1, 1*minMS); f.Views5m != 1 {
		t.Fatalf("views as of minute 1 = %d, want 1", f.Views5m)
	}
}

func TestOldBucketsArePruned(t *testing.T) {
	s := NewState(DefaultConfig, nil)
	for m := int64(0); m < 200; m++ {
		s.Apply(act(1, 0, events.ActionPlayTime, m*minMS))
	}
	if n := len(s.Users[1].Buckets); n > DefaultConfig.LongMin {
		t.Fatalf("%d buckets kept, want <= %d", n, DefaultConfig.LongMin)
	}
}

func TestCheckpointRejectsOtherVersions(t *testing.T) {
	var buf bytes.Buffer
	gob.NewEncoder(&buf).Encode(NewState(DefaultConfig, nil)) // version-1 format: a bare State
	if _, err := Unmarshal(buf.Bytes(), nil); err == nil || !strings.Contains(err.Error(), "-reset") {
		t.Fatalf("bare v1 state: got %v, want a version error", err)
	}
	buf.Reset()
	gob.NewEncoder(&buf).Encode(checkpoint{Version: CheckpointVersion + 1, State: NewState(DefaultConfig, nil)})
	if _, err := Unmarshal(buf.Bytes(), nil); err == nil {
		t.Fatal("newer version accepted")
	}
}

func TestCheckpointRoundTripContinuesIdentically(t *testing.T) {
	tags := []int{7, 8}
	a, b := NewState(DefaultConfig, tags), NewState(DefaultConfig, tags)
	first := []events.Action{act(1, 0, events.ActionPlayTime, 0), act(1, 0, events.ActionLike, 0)}
	second := []events.Action{act(1, 1, events.ActionPlayTime, 2*minMS), act(1, 1, events.ActionLongView, 2*minMS)}
	for _, x := range first {
		a.Apply(x)
		b.Apply(x)
	}
	blob, err := b.Marshal()
	if err != nil {
		t.Fatal(err)
	}
	restored, err := Unmarshal(blob, tags)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range second {
		a.Apply(x)
		restored.Apply(x)
	}
	fa, fr := a.User(1, 3*minMS), restored.User(1, 3*minMS)
	if fa.Views5m != fr.Views5m || fa.LikeRate5m != fr.LikeRate5m || fa.TagAffinity[8] != fr.TagAffinity[8] ||
		len(fa.Recent) != len(fr.Recent) || a.Item(1, 3*minMS) != restored.Item(1, 3*minMS) {
		t.Fatalf("restored state diverged:\n%+v\n%+v", fa, fr)
	}
}

func TestItemDayWindow(t *testing.T) {
	s := NewState(DefaultConfig, nil)
	hour := int64(3_600_000)
	s.Apply(act(1, 5, events.ActionPlayTime, 0))
	s.Apply(act(1, 5, events.ActionLike, 0))
	s.Apply(act(2, 5, events.ActionPlayTime, 3*hour))
	s.Apply(act(2, 5, events.ActionLongView, 3*hour))
	s.Apply(act(3, 5, events.ActionPlayTime, 10*hour))
	f := s.Item(5, 10*hour)
	if f.Views24h != 3 || math.Abs(f.LikeRate24h-1.0/3) > 1e-9 || math.Abs(f.LongViewRate24h-1.0/3) > 1e-9 {
		t.Fatalf("item day features %+v", f)
	}
	if f := s.Item(5, 25*hour); f.Views24h != 2 { // hour 0 left the window
		t.Fatalf("after 25h: %+v", f)
	}
}
