// Command benchretrieval compares exact and HNSW retrieval in Go: recall against exact
// search and single-query latency, over an efSearch sweep.
//
// Method matches python/scripts/bench_faiss.py: one query at a time on one goroutine, as a
// request is served; each configuration timed in several rounds in shuffled order and the
// median p50/p99 across rounds reported. Catalogs: the real MF item embeddings, plus
// synthetic ones (a random real item + Gaussian noise of 0.25 x the per-dimension std) to
// show where HNSW starts paying off.
//
//	go run ./cmd/benchretrieval -out ../results/phase2_retrieval.csv
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/clock"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

type config struct {
	index string // "exact" or "hnsw"
	ef, k int
}

type row struct {
	catalog                     string
	nItems                      int
	cfg                         config
	recall, p50, p99, buildSecs float64
}

func main() {
	dir := flag.String("artifacts", "../artifacts/serving", "exported artifacts")
	sizesFlag := flag.String("synthetic", "100000", "comma-separated synthetic catalog sizes (empty for none)")
	nQueries := flag.Int("queries", 1000, "queries per configuration")
	rounds := flag.Int("rounds", 3, "timing rounds per configuration")
	out := flag.String("out", "../results/phase2_retrieval.csv", "output CSV")
	flag.Parse()

	art, err := artifacts.Load(*dir)
	if err != nil {
		log.Fatal(err)
	}
	rng := rand.New(rand.NewSource(0))
	var queries [][]float32
	for len(queries) < *nQueries {
		if u := rng.Intn(art.Manifest.NUsers); art.Known[u] {
			queries = append(queries, art.Users.Row(u))
		}
	}

	rows := bench("real", art.Items, queries, *rounds)
	for _, s := range strings.Split(*sizesFlag, ",") {
		if s = strings.TrimSpace(s); s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			log.Fatalf("bad -synthetic size %q", s)
		}
		rows = append(rows, bench("synthetic", synthetic(art.Items, n, 0.25, 0), queries, *rounds)...)
	}
	if err := write(*out, rows); err != nil {
		log.Fatal(err)
	}
	log.Printf("wrote %s", *out)
}

func bench(catalog string, items *artifacts.Embeddings, queries [][]float32, rounds int) []row {
	t := clock.Now()
	exact := retrieval.NewExact(items)
	exactBuild := clock.Since(t).Seconds()
	t = clock.Now()
	hnsw := retrieval.NewHNSW(items, retrieval.DefaultHNSWConfig)
	hnswBuild := clock.Since(t).Seconds()
	log.Printf("%s n=%d: built HNSW in %.1fs", catalog, items.N, hnswBuild)

	ks := []int{100, 1000}
	var configs []config
	for _, k := range ks {
		configs = append(configs, config{"exact", 0, k})
		seen := map[int]bool{}
		for _, ef := range []int{16, 32, 64, 128, 256, 512, 1024, 2048} {
			if e := max(ef, k); !seen[e] { // ef < k behaves like ef = k
				seen[e] = true
				configs = append(configs, config{"hnsw", e, k})
			}
		}
	}

	truth := map[int][][]retrieval.Candidate{}
	for _, k := range ks {
		for _, q := range queries {
			truth[k] = append(truth[k], exact.Retrieve(q, k))
		}
	}
	// One HNSW retriever per ef value, sharing the graph.
	retrievers := map[config]retrieval.Retriever{}
	for _, c := range configs {
		if c.index == "exact" {
			retrievers[c] = exact
		} else {
			retrievers[c] = hnsw.WithEfSearch(c.ef)
		}
	}

	recall := map[config]float64{}
	lat := map[config][][2]float64{}
	for r := 0; r < rounds; r++ {
		order := append([]config(nil), configs...)
		rand.New(rand.NewSource(int64(r))).Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		for _, c := range order {
			ret := retrievers[c]
			for _, q := range queries[:min(50, len(queries))] { // warm-up
				ret.Retrieve(q, c.k)
			}
			got := make([][]retrieval.Candidate, len(queries))
			times := make([]float64, len(queries))
			for i, q := range queries {
				t := clock.Now()
				got[i] = ret.Retrieve(q, c.k)
				times[i] = float64(clock.Since(t).Nanoseconds()) / 1e3
			}
			recall[c] = retrieval.Recall(got, truth[c.k])
			sort.Float64s(times)
			lat[c] = append(lat[c], [2]float64{pct(times, 50), pct(times, 99)})
		}
	}

	var rows []row
	for _, c := range configs {
		var p50s, p99s []float64
		for _, l := range lat[c] {
			p50s, p99s = append(p50s, l[0]), append(p99s, l[1])
		}
		build := exactBuild
		if c.index == "hnsw" {
			build = hnswBuild
		}
		rows = append(rows, row{catalog, items.N, c, recall[c], median(p50s), median(p99s), build})
	}
	for _, k := range ks {
		var e, best *row
		for i := range rows {
			r := &rows[i]
			if r.cfg.k != k {
				continue
			}
			if r.cfg.index == "exact" {
				e = r
			} else if r.recall >= 0.95 && (best == nil || r.p99 < best.p99) {
				best = r
			}
		}
		msg := "hnsw never reaches 0.95"
		if best != nil {
			msg = fmt.Sprintf("hnsw@0.95 ef=%d recall %.3f p99 %.0fus", best.cfg.ef, best.recall, best.p99)
		}
		log.Printf("%s n=%d k=%d: exact p99 %.0fus | %s", catalog, items.N, k, e.p99, msg)
	}
	return rows
}

// synthetic scales the catalog up like python/recsys/ann.py:synthetic_items.
func synthetic(items *artifacts.Embeddings, n int, noise float64, seed int64) *artifacts.Embeddings {
	dim := items.Dim
	mean, std := make([]float64, dim), make([]float64, dim)
	for i := 0; i < items.N; i++ {
		for j, v := range items.Row(i) {
			mean[j] += float64(v)
		}
	}
	for j := range mean {
		mean[j] /= float64(items.N)
	}
	for i := 0; i < items.N; i++ {
		for j, v := range items.Row(i) {
			std[j] += (float64(v) - mean[j]) * (float64(v) - mean[j])
		}
	}
	for j := range std {
		std[j] = math.Sqrt(std[j] / float64(items.N))
	}
	rng := rand.New(rand.NewSource(seed))
	data := make([]float32, n*dim)
	for i := 0; i < n; i++ {
		base := items.Row(rng.Intn(items.N))
		for j := 0; j < dim; j++ {
			data[i*dim+j] = base[j] + float32(rng.NormFloat64()*noise*std[j])
		}
	}
	return &artifacts.Embeddings{N: n, Dim: dim, Data: data}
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

func write(path string, rows []row) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	w.Write([]string{"catalog", "n_items", "index", "ef_search", "k", "index_recall", "p50_us", "p99_us", "build_s"})
	for _, r := range rows {
		ef := ""
		if r.cfg.index == "hnsw" {
			ef = strconv.Itoa(r.cfg.ef)
		}
		w.Write([]string{r.catalog, strconv.Itoa(r.nItems), r.cfg.index, ef, strconv.Itoa(r.cfg.k),
			strconv.FormatFloat(r.recall, 'f', 4, 64), strconv.FormatFloat(r.p50, 'f', 1, 64),
			strconv.FormatFloat(r.p99, 'f', 1, 64), strconv.FormatFloat(r.buildSecs, 'f', 2, 64)})
	}
	w.Flush()
	return w.Error()
}
