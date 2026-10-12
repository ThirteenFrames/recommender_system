// Command loadgen load-tests the serving service and records per-stage latency.
//
// It is open-loop: requests are sent on a fixed schedule (-rate per second) whether or not
// earlier ones have returned, so a slow server shows up as latency instead of quietly
// lowering the offered load (coordinated omission). Each request goes to a uniformly random
// user. Every response's client latency and server stage timings go to a CSV under
// results/raw/; a p50/p99 summary per stage is printed and, with -summary, appended as one
// row (tagged with -label) to a summary CSV.
//
//	go run ./cmd/loadgen -rate 200 -duration 30s -label exact -summary ../results/phase2_latency.csv
package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ThirteenFrames/recommender_system/go/internal/clock"
)

var stages = []string{"features", "retrieve", "prerank", "rank", "rerank", "total"}

type sample struct {
	start      time.Time
	userID     int
	status     int
	clientUS   float64
	source     string
	timings    map[string]float64
	skipped    []string
	overBudget bool
	err        string
}

type response struct {
	Source     string             `json:"source"`
	TimingsUS  map[string]float64 `json:"timings_us"`
	Skipped    []string           `json:"skipped"`
	OverBudget bool               `json:"over_budget"`
}

func main() {
	url := flag.String("url", "http://127.0.0.1:8080", "server base URL")
	manifest := flag.String("artifacts", "../artifacts/serving", "artifacts dir, for n_users")
	rate := flag.Float64("rate", 100, "requests per second (open loop)")
	duration := flag.Duration("duration", 10*time.Second, "how long to send")
	k := flag.Int("k", 50, "feed size per request")
	maxInflight := flag.Int("max-inflight", 2000, "drop a send (and count it) if this many are outstanding")
	out := flag.String("out", "../results/raw/latency.csv", "per-request CSV")
	summary := flag.String("summary", "", "append a one-row summary to this CSV")
	label := flag.String("label", "", "label for the summary row, e.g. the retriever")
	seed := flag.Int64("seed", 1, "user sampling seed")
	flag.Parse()

	nUsers, err := readNUsers(filepath.Join(*manifest, "manifest.json"))
	if err != nil {
		log.Fatal(err)
	}
	client := &http.Client{
		Timeout:   5 * time.Second,
		Transport: &http.Transport{MaxIdleConnsPerHost: *maxInflight, MaxConnsPerHost: *maxInflight},
	}
	rng := rand.New(rand.NewSource(*seed))

	var (
		mu      sync.Mutex
		samples []sample
		wg      sync.WaitGroup
		sem     = make(chan struct{}, *maxInflight)
		dropped int
	)
	interval := time.Duration(float64(time.Second) / *rate)
	n := int(duration.Seconds() * *rate)
	start := time.Now()
	for i := 0; i < n; i++ {
		time.Sleep(time.Until(start.Add(time.Duration(i) * interval)))
		select {
		case sem <- struct{}{}:
		default:
			dropped++
			continue
		}
		userID := rng.Intn(nUsers)
		wg.Add(1)
		go func() {
			defer func() { <-sem; wg.Done() }()
			s := request(client, *url, userID, *k)
			mu.Lock()
			samples = append(samples, s)
			mu.Unlock()
		}()
	}
	wg.Wait()
	elapsed := time.Since(start)

	if err := writeCSV(*out, samples); err != nil {
		log.Fatal(err)
	}
	stats := summarize(samples, dropped, elapsed, *rate)
	log.Printf("wrote %d samples to %s", len(samples), *out)
	if *summary != "" {
		if err := appendSummary(*summary, *label, stats); err != nil {
			log.Fatal(err)
		}
	}
}

func request(client *http.Client, base string, userID, k int) sample {
	s := sample{start: clock.Now(), userID: userID}
	resp, err := client.Get(fmt.Sprintf("%s/recommend?user_id=%d&k=%d", base, userID, k))
	if err != nil {
		s.err = err.Error()
		s.clientUS = us(clock.Since(s.start))
		return s
	}
	defer resp.Body.Close()
	s.status = resp.StatusCode
	var body response
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		s.err = "decode: " + err.Error()
	}
	s.clientUS = us(clock.Since(s.start))
	s.source, s.timings, s.skipped, s.overBudget = body.Source, body.TimingsUS, body.Skipped, body.OverBudget
	return s
}

func us(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }

func readNUsers(path string) (int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	var m struct {
		NUsers int `json:"n_users"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return 0, err
	}
	return m.NUsers, nil
}

func writeCSV(path string, samples []sample) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	header := []string{"start_unix_us", "user_id", "status", "source", "client_us"}
	for _, st := range stages {
		header = append(header, st+"_us")
	}
	header = append(header, "skipped", "over_budget", "error")
	w.Write(header)
	sort.Slice(samples, func(i, j int) bool { return samples[i].start.Before(samples[j].start) })
	for _, s := range samples {
		row := []string{
			strconv.FormatInt(s.start.UnixMicro(), 10), strconv.Itoa(s.userID), strconv.Itoa(s.status),
			s.source, strconv.FormatFloat(s.clientUS, 'f', 1, 64),
		}
		for _, st := range stages {
			row = append(row, strconv.FormatFloat(s.timings[st], 'f', 1, 64))
		}
		row = append(row, strings.Join(s.skipped, "|"), strconv.FormatBool(s.overBudget), s.err)
		w.Write(row)
	}
	w.Flush()
	return w.Error()
}

// runStats is one load-test run, as a summary row.
type runStats struct {
	rate                                      float64
	elapsed                                   time.Duration
	ok, failed, dropped, overBudget, degraded int
	p50, p99                                  map[string]float64
}

func summarize(samples []sample, dropped int, elapsed time.Duration, rate float64) runStats {
	ok, overBudget, degraded := 0, 0, 0
	byStage := map[string][]float64{}
	for _, s := range samples {
		if s.err != "" || s.status != http.StatusOK {
			continue
		}
		ok++
		if s.overBudget {
			overBudget++
		}
		if len(s.skipped) > 0 {
			degraded++
		}
		byStage["client"] = append(byStage["client"], s.clientUS)
		for _, st := range stages {
			byStage[st] = append(byStage[st], s.timings[st])
		}
	}
	fmt.Printf("offered %.0f req/s for %v: %d ok, %d failed, %d dropped (max in-flight), %d over budget, %d degraded\n",
		rate, elapsed.Round(time.Millisecond), ok, len(samples)-ok, dropped, overBudget, degraded)
	stats := runStats{rate: rate, elapsed: elapsed, ok: ok, failed: len(samples) - ok, dropped: dropped,
		overBudget: overBudget, degraded: degraded, p50: map[string]float64{}, p99: map[string]float64{}}
	fmt.Printf("%-9s %10s %10s %10s\n", "stage", "p50 (us)", "p99 (us)", "max (us)")
	for _, st := range append(stages, "client") {
		v := byStage[st]
		if len(v) == 0 {
			continue
		}
		sort.Float64s(v)
		stats.p50[st], stats.p99[st] = pct(v, 50), pct(v, 99)
		fmt.Printf("%-9s %10.0f %10.0f %10.0f\n", st, pct(v, 50), pct(v, 99), v[len(v)-1])
	}
	return stats
}

func appendSummary(path, label string, s runStats) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	_, statErr := os.Stat(path)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	cols := append(append([]string{}, stages...), "client")
	if os.IsNotExist(statErr) {
		header := []string{"label", "offered_rps", "achieved_rps", "ok", "failed", "dropped", "over_budget", "degraded"}
		for _, c := range cols {
			header = append(header, c+"_p50_us", c+"_p99_us")
		}
		w.Write(header)
	}
	f64 := func(v float64) string { return strconv.FormatFloat(v, 'f', 1, 64) }
	row := []string{label, f64(s.rate), f64(float64(s.ok) / s.elapsed.Seconds()), strconv.Itoa(s.ok),
		strconv.Itoa(s.failed), strconv.Itoa(s.dropped), strconv.Itoa(s.overBudget), strconv.Itoa(s.degraded)}
	for _, c := range cols {
		row = append(row, f64(s.p50[c]), f64(s.p99[c]))
	}
	w.Write(row)
	w.Flush()
	return w.Error()
}

// pct is the nearest-rank percentile of sorted values.
func pct(sorted []float64, p float64) float64 {
	i := int(float64(len(sorted))*p/100+0.5) - 1
	return sorted[max(0, min(i, len(sorted)-1))]
}
