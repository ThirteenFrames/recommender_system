// Command benchranker measures the rank stage's model cost against model size: the time to
// score one request's 100 candidates with the first n trees of the full LightGBM model.
//
// Real model (artifacts/ranker/model_full.json) and real feature vectors (sample_vectors.json),
// both written by python/scripts/train_ranker.py. One request at a time on one goroutine;
// each size timed in several rounds in shuffled order, median p50/p99 reported - the same
// method as cmd/benchretrieval. Pairs with results/phase2_ranker_curve.csv (AUC vs size).
//
//	go run ./cmd/benchranker -out ../results/phase2_ranker_cost.csv
package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"log"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/ThirteenFrames/recommender_system/go/internal/clock"
	"github.com/ThirteenFrames/recommender_system/go/internal/ranking"
)

func main() {
	dir := flag.String("ranker", "../artifacts/ranker", "train_ranker.py output directory")
	sizesFlag := flag.String("trees", "10,20,30,40,50,60,80,100,120,150,200,250,300,400,510", "model sizes to time")
	candidates := flag.Int("candidates", 100, "candidates scored per request (the pre-rank output size)")
	requests := flag.Int("requests", 2000, "requests per size per round")
	rounds := flag.Int("rounds", 3, "timing rounds")
	out := flag.String("out", "../results/phase2_ranker_cost.csv", "output CSV")
	flag.Parse()

	full, err := ranking.LoadModel(filepath.Join(*dir, "model_full.json"))
	if err != nil {
		log.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(*dir, "sample_vectors.json"))
	if err != nil {
		log.Fatal(err)
	}
	var vectors [][]float64
	if err := json.Unmarshal(b, &vectors); err != nil {
		log.Fatal(err)
	}
	var sizes []int
	for _, s := range strings.Split(*sizesFlag, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			log.Fatalf("bad size %q", s)
		}
		sizes = append(sizes, min(n, full.NTrees()))
	}

	lat := map[int][][2]float64{}
	var sink float64 // keeps the compiler from dropping the work
	for r := 0; r < *rounds; r++ {
		order := append([]int(nil), sizes...)
		rand.New(rand.NewSource(int64(r))).Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		for _, n := range order {
			m := full.Truncated(n)
			times := make([]float64, *requests)
			for q := 0; q < *requests+50; q++ { // first 50 are warm-up
				start := (q * *candidates) % len(vectors)
				t := clock.Now()
				for c := 0; c < *candidates; c++ {
					sink += m.Predict(vectors[(start+c)%len(vectors)])
				}
				if q >= 50 {
					times[q-50] = float64(clock.Since(t).Nanoseconds()) / 1e3
				}
			}
			sort.Float64s(times)
			lat[n] = append(lat[n], [2]float64{pct(times, 50), pct(times, 99)})
		}
	}

	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		log.Fatal(err)
	}
	f, err := os.Create(*out)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	w := csv.NewWriter(f)
	w.Write([]string{"n_trees", "candidates", "p50_us", "p99_us", "ns_per_tree_walk"})
	for _, n := range sizes {
		var p50s, p99s []float64
		for _, l := range lat[n] {
			p50s, p99s = append(p50s, l[0]), append(p99s, l[1])
		}
		p50, p99 := median(p50s), median(p99s)
		perWalk := p50 * 1e3 / float64(n**candidates)
		w.Write([]string{strconv.Itoa(n), strconv.Itoa(*candidates), strconv.FormatFloat(p50, 'f', 1, 64),
			strconv.FormatFloat(p99, 'f', 1, 64), strconv.FormatFloat(perWalk, 'f', 2, 64)})
		log.Printf("%4d trees: p50 %7.1f us, p99 %7.1f us (%.1f ns per tree walk)", n, p50, p99, perWalk)
	}
	w.Flush()
	if sink == 0 {
		log.Print("") // sink is never exactly 0; this only defeats dead-code elimination
	}
	log.Printf("wrote %s", *out)
}

func pct(sorted []float64, p float64) float64 {
	i := int(float64(len(sorted))*p/100+0.5) - 1
	return sorted[max(0, min(i, len(sorted)-1))]
}

func median(v []float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}
