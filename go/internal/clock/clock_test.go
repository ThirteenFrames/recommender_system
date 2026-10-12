package clock

import (
	"testing"
	"time"
)

func TestResolvesMicroseconds(t *testing.T) {
	zero := 0
	for i := 0; i < 200; i++ {
		start := Now()
		s := 0
		for j := 0; j < 20000; j++ { // roughly 5-20 us of work
			s += j
		}
		_ = s
		if Since(start) <= 0 {
			zero++
		}
	}
	if zero > 2 {
		t.Fatalf("%d of 200 short intervals measured as zero", zero)
	}
}

func TestTracksWallClock(t *testing.T) {
	a, b := Now(), time.Now()
	if d := a.Sub(b); d > 50*time.Millisecond || d < -50*time.Millisecond {
		t.Fatalf("clock.Now %v drifted from time.Now %v", a, b)
	}
	start := Now()
	time.Sleep(20 * time.Millisecond)
	if d := Since(start); d < 15*time.Millisecond || d > 200*time.Millisecond {
		t.Fatalf("20ms sleep measured as %v", d)
	}
}
