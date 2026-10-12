// Package replay turns KuaiRand views into the impression and action events of the fixed
// schema, in emission order. The simulator publishes them to Redis Streams; the offline
// feature replay feeds the same sequence straight into the feature code, so training and
// serving see identical event streams.
//
// Reaction delays are simulated: KuaiRand stores one timestamp per view, so the impression
// is emitted at T and every action at T + min(play_time, 30 s).
package replay

import (
	"container/heap"
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"strconv"

	"github.com/ThirteenFrames/recommender_system/go/internal/events"
)

// MaxDelayMS caps the simulated reaction delay.
const MaxDelayMS = 30_000

// View is one row of data/processed/replay.csv (written by python/scripts/export_replay.py).
type View struct {
	TS, UserID, ItemID int64
	Log, Split         string
	PlayTimeMS         int64
	Flags              map[events.ActionType]bool // binary reactions that happened
}

// binaryColumns maps CSV columns to the action each emits when it is 1 (docs/DATA.md).
var binaryColumns = []struct {
	col string
	typ events.ActionType
}{
	{"is_click", events.ActionClick}, {"is_like", events.ActionLike}, {"is_follow", events.ActionFollow},
	{"is_comment", events.ActionComment}, {"is_forward", events.ActionForward}, {"is_hate", events.ActionHate},
	{"long_view", events.ActionLongView}, {"is_profile_enter", events.ActionProfileEnter},
}

// Split turns a view into its impression and actions. play_time is always emitted, binary
// actions only when they happened; all actions share the delayed timestamp.
func Split(v View) (events.Impression, []events.Action) {
	rid := events.RequestID(v.UserID, v.ItemID, v.TS)
	imp := events.Impression{RequestID: rid, UserID: v.UserID, ItemID: v.ItemID, TS: v.TS}
	at := v.TS + min(max(v.PlayTimeMS, 0), MaxDelayMS)
	acts := []events.Action{{RequestID: rid, UserID: v.UserID, ItemID: v.ItemID,
		Type: events.ActionPlayTime, Value: float64(v.PlayTimeMS), TS: at}}
	for _, b := range binaryColumns {
		if v.Flags[b.typ] {
			acts = append(acts, events.Action{RequestID: rid, UserID: v.UserID, ItemID: v.ItemID,
				Type: b.typ, Value: 1, TS: at})
		}
	}
	return imp, acts
}

// Reader streams views from the replay CSV, which is sorted by time.
type Reader struct {
	r   *csv.Reader
	f   io.Closer
	col map[string]int
}

func Open(path string) (*Reader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	r := csv.NewReader(f)
	r.ReuseRecord = true
	header, err := r.Read()
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("replay: header: %w", err)
	}
	col := map[string]int{}
	for i, h := range header {
		col[h] = i
	}
	for _, need := range []string{"time_ms", "user_id", "video_id", "log", "split", "play_time_ms"} {
		if _, ok := col[need]; !ok {
			f.Close()
			return nil, fmt.Errorf("replay: %s has no %q column", path, need)
		}
	}
	return &Reader{r: r, f: f, col: col}, nil
}

func (rd *Reader) Close() error { return rd.f.Close() }

// Next returns the next view, or io.EOF.
func (rd *Reader) Next() (View, error) {
	rec, err := rd.r.Read()
	if err != nil {
		return View{}, err
	}
	num := func(name string) (int64, error) {
		// Some columns are written as floats ("1.0") by pandas.
		f, err := strconv.ParseFloat(rec[rd.col[name]], 64)
		return int64(f), err
	}
	var v View
	for _, p := range []struct {
		name string
		dst  *int64
	}{{"time_ms", &v.TS}, {"user_id", &v.UserID}, {"video_id", &v.ItemID}, {"play_time_ms", &v.PlayTimeMS}} {
		if *p.dst, err = num(p.name); err != nil {
			return View{}, fmt.Errorf("replay: %s: %w", p.name, err)
		}
	}
	v.Log, v.Split = rec[rd.col["log"]], rec[rd.col["split"]]
	v.Flags = map[events.ActionType]bool{}
	for _, b := range binaryColumns {
		if i, ok := rd.col[b.col]; ok && rec[i] != "0" && rec[i] != "0.0" && rec[i] != "" {
			v.Flags[b.typ] = true
		}
	}
	return v, nil
}

// Event is one impression or action with the time it is emitted (= its event time).
type Event struct {
	EmitTS     int64
	Impression *events.Impression
	Action     *events.Action
	View       *View // the source view; the offline replay uses Split and Log
	seq        int64
}

// Stream yields events in emission order: by EmitTS, ties in the order the views were read
// (an impression always precedes its own actions).
type Stream struct {
	src     *Reader
	pending eventHeap
	next    *View
	seq     int64
	done    bool
}

func NewStream(src *Reader) *Stream { return &Stream{src: src} }

// Next returns the next event, or io.EOF when the replay is exhausted.
func (s *Stream) Next() (Event, error) {
	for {
		if err := s.peek(); err != nil {
			return Event{}, err
		}
		// A pending event is safe to emit once no unread view can be emitted before it:
		// views arrive sorted by T, and a view's impression is emitted at T.
		if len(s.pending) > 0 && (s.next == nil || s.pending[0].EmitTS < s.next.TS) {
			return heap.Pop(&s.pending).(Event), nil
		}
		if s.next == nil {
			return Event{}, io.EOF
		}
		v := s.next
		s.next = nil
		imp, acts := Split(*v)
		s.push(Event{EmitTS: imp.TS, Impression: &imp, View: v})
		for i := range acts {
			s.push(Event{EmitTS: acts[i].TS, Action: &acts[i], View: v})
		}
	}
}

func (s *Stream) peek() error {
	if s.next != nil || s.done {
		return nil
	}
	v, err := s.src.Next()
	if err == io.EOF {
		s.done = true
		return nil
	}
	if err != nil {
		return err
	}
	s.next = &v
	return nil
}

func (s *Stream) push(e Event) {
	e.seq = s.seq
	s.seq++
	heap.Push(&s.pending, e)
}

type eventHeap []Event

func (h eventHeap) Len() int { return len(h) }
func (h eventHeap) Less(i, j int) bool {
	if h[i].EmitTS != h[j].EmitTS {
		return h[i].EmitTS < h[j].EmitTS
	}
	return h[i].seq < h[j].seq
}
func (h eventHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *eventHeap) Push(x any)   { *h = append(*h, x.(Event)) }
func (h *eventHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}
