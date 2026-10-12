//go:build windows

package clock

import (
	"syscall"
	"time"
	"unsafe"
)

var (
	kernel32 = syscall.NewLazyDLL("kernel32.dll")
	qpc      = kernel32.NewProc("QueryPerformanceCounter")
	qpf      = kernel32.NewProc("QueryPerformanceFrequency")

	freq     int64
	baseTick int64
	baseTime time.Time
)

func ticks() int64 {
	var t int64
	qpc.Call(uintptr(unsafe.Pointer(&t)))
	return t
}

func init() {
	qpf.Call(uintptr(unsafe.Pointer(&freq)))
	baseTick, baseTime = ticks(), time.Now()
}

func now() time.Time {
	d := ticks() - baseTick
	// Split to avoid overflowing d * 1e9 on long uptimes.
	sec, rem := d/freq, d%freq
	return baseTime.Add(time.Duration(sec)*time.Second + time.Duration(rem*int64(time.Second)/freq))
}
