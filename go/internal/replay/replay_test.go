package replay

import (
	"io"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/ThirteenFrames/recommender_system/go/internal/events"
)

const header = "time_ms,user_id,video_id,log,split,is_click,is_like,is_follow,is_comment,is_forward,is_hate,long_view,is_profile_enter,play_time_ms\n"

func writeReplay(t *testing.T, rows string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "replay.csv")
	if err := os.WriteFile(p, []byte(header+rows), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSplitEmitsPlayTimeAlwaysAndFlagsWhenSet(t *testing.T) {
	v := View{TS: 1000, UserID: 1, ItemID: 2, PlayTimeMS: 45_000,
		Flags: map[events.ActionType]bool{events.ActionLike: true, events.ActionLongView: true}}
	imp, acts := Split(v)
	if imp != (events.Impression{RequestID: "1-2-1000", UserID: 1, ItemID: 2, TS: 1000}) {
		t.Fatalf("impression %+v", imp)
	}
	var types []events.ActionType
	for _, a := range acts {
		types = append(types, a.Type)
		if a.TS != 1000+MaxDelayMS || a.RequestID != "1-2-1000" {
			t.Errorf("action %+v: want ts %d (delay capped at 30s)", a, 1000+MaxDelayMS)
		}
	}
	want := []events.ActionType{events.ActionPlayTime, events.ActionLike, events.ActionLongView}
	if !reflect.DeepEqual(types, want) {
		t.Fatalf("types %v, want %v", types, want)
	}
	if !events.IsPositive(acts) {
		t.Fatal("liked view should be positive under the label rule")
	}
}

func TestStreamEmitsInEmissionOrder(t *testing.T) {
	// View A at t=0 watched 5s (actions at 5000); view B at t=1000 watched 1s (actions at 2000).
	p := writeReplay(t, ""+
		"0,1,10,standard,train,0,1,0,0,0,0,0,0,5000\n"+
		"1000,2,20,random,valid,0,0,0,0,0,0,0,0,1000\n")
	r, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	s := NewStream(r)
	var got []string
	for {
		e, err := s.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if e.Impression != nil {
			got = append(got, "imp:"+e.Impression.RequestID)
		} else {
			got = append(got, string(e.Action.Type)+":"+e.Action.RequestID)
		}
	}
	want := []string{"imp:1-10-0", "imp:2-20-1000", "play_time:2-20-1000", "play_time:1-10-0", "like:1-10-0"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v\nwant %v", got, want)
	}
}
