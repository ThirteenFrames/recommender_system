package events

import (
	"reflect"
	"testing"
)

func TestImpressionRoundTrip(t *testing.T) {
	in := Impression{RequestID: RequestID(1, 2, 3), UserID: 1, ItemID: 2, TS: 3}
	values, err := Encode(in)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"request_id":"1-2-3","user_id":1,"item_id":2,"ts":3}`
	if values[FieldData] != want {
		t.Fatalf("encoded %v, want %s", values[FieldData], want)
	}
	var out Impression
	if err := Decode(values, &out); err != nil {
		t.Fatal(err)
	}
	if out != in {
		t.Fatalf("got %+v, want %+v", out, in)
	}
}

func TestActionRoundTrip(t *testing.T) {
	in := Action{RequestID: "r", UserID: 1, ItemID: 2, Type: ActionPlayTime, Value: 4810, TS: 5}
	values, err := Encode(in)
	if err != nil {
		t.Fatal(err)
	}
	var out Action
	if err := Decode(values, &out); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(out, in) {
		t.Fatalf("got %+v, want %+v", out, in)
	}
}

func TestIsPositive(t *testing.T) {
	cases := []struct {
		name    string
		actions []Action
		want    bool
	}{
		{"no actions", nil, false},
		{"play time only", []Action{{Type: ActionPlayTime, Value: 60000}}, false},
		{"click only", []Action{{Type: ActionClick, Value: 1}}, false},
		{"like", []Action{{Type: ActionPlayTime, Value: 900}, {Type: ActionLike, Value: 1}}, true},
		{"long view", []Action{{Type: ActionLongView, Value: 1}}, true},
	}
	for _, c := range cases {
		if got := IsPositive(c.actions); got != c.want {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
}
