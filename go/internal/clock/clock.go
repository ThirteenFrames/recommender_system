// Package clock provides a high-resolution wall clock for latency measurement.
//
// On Windows, Go's time.Now advances in steps of roughly 0.3-1 ms (measured on the dev
// machine: a 20 us loop read as 0 in 989 of 1000 runs), which zeroes out sub-millisecond
// stage timings. Now anchors time.Now once and advances it with the OS high-resolution
// counter (QueryPerformanceCounter on Windows); elsewhere it is time.Now.
package clock

import "time"

// Now returns the current time with sub-microsecond resolution.
func Now() time.Time { return now() }

// Since is Now().Sub(t).
func Since(t time.Time) time.Duration { return Now().Sub(t) }
