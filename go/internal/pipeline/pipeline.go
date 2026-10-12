// Package pipeline runs the recommendation funnel: retrieve -> pre-rank -> rank -> re-rank,
// within a latency budget.
//
// Budget enforcement is at stage boundaries: before each optional stage (pre-rank, rank),
// the pipeline checks the time left and skips the stage if less than its reserve remains,
// passing the candidates through in their current order. Retrieval and re-rank always run.
// A request that still ends over budget is flagged, not cut off mid-stage.
package pipeline

import (
	"time"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/clock"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

type Config struct {
	RetrieveK      int
	PrerankK       int
	PrerankWeight  float32
	Budget         time.Duration
	PrerankReserve time.Duration // skip pre-rank if less than this is left
	RankReserve    time.Duration // skip rank if less than this is left
	Rerank         RerankRules
}

// DefaultConfig takes the funnel sizes and pre-rank weight from the exported manifest.
func DefaultConfig(m artifacts.Manifest) Config {
	return Config{
		RetrieveK:      m.Prerank.RetrieveK,
		PrerankK:       m.Prerank.PrerankK,
		PrerankWeight:  m.Prerank.WeightLogPop,
		Budget:         50 * time.Millisecond,
		PrerankReserve: 5 * time.Millisecond,
		RankReserve:    10 * time.Millisecond,
		Rerank:         DefaultRerankRules,
	}
}

type Pipeline struct {
	art       *artifacts.Artifacts
	retriever retrieval.Retriever
	ranker    Ranker
	cfg       Config
	now       func() time.Time // injectable for tests
}

func New(art *artifacts.Artifacts, retriever retrieval.Retriever, ranker Ranker, cfg Config) *Pipeline {
	return &Pipeline{art: art, retriever: retriever, ranker: ranker, cfg: cfg, now: clock.Now}
}

// Timings are per-stage wall times; a skipped stage reports 0.
type Timings struct {
	Retrieve, Prerank, Rank, Rerank, Total time.Duration
}

type Result struct {
	Source     string // "mf" or "popularity"
	Items      []retrieval.Candidate
	Timings    Timings
	Skipped    []string // optional stages skipped to stay within budget
	OverBudget bool
	Relaxed    int // re-rank positions filled by relaxing a rule
}

// Recommend returns a feed of k items for the user.
func (p *Pipeline) Recommend(userID, k int) Result {
	start := p.now()
	deadline := start.Add(p.cfg.Budget)
	var res Result
	stage := func(d *time.Duration, f func()) {
		t := p.now()
		f()
		*d = p.now().Sub(t)
	}

	var cands []retrieval.Candidate
	stage(&res.Timings.Retrieve, func() {
		if p.art.Known[userID] {
			res.Source = "mf"
			cands = p.retriever.Retrieve(p.art.Users.Row(userID), p.cfg.RetrieveK)
		} else {
			res.Source = "popularity"
			pop := p.art.Popularity
			n := min(p.cfg.RetrieveK, len(pop.Items))
			cands = make([]retrieval.Candidate, n)
			for i := range cands {
				cands[i] = retrieval.Candidate{ItemID: pop.Items[i], Score: float32(pop.Scores[i])}
			}
		}
	})

	// Pre-rank needs a user vector; cold users' candidates are already the popularity order.
	if res.Source == "mf" {
		if deadline.Sub(p.now()) < p.cfg.PrerankReserve {
			res.Skipped = append(res.Skipped, "prerank")
			cands = cands[:min(p.cfg.PrerankK, len(cands))]
		} else {
			stage(&res.Timings.Prerank, func() {
				cands = Prerank(p.art.Users.Row(userID), cands, p.art.Items, p.art.PopCount, p.cfg.PrerankWeight, p.cfg.PrerankK)
			})
		}
	} else {
		cands = cands[:min(p.cfg.PrerankK, len(cands))]
	}

	if deadline.Sub(p.now()) < p.cfg.RankReserve {
		res.Skipped = append(res.Skipped, "rank")
	} else {
		stage(&res.Timings.Rank, func() { cands = p.ranker.Rank(userID, cands) })
	}

	stage(&res.Timings.Rerank, func() {
		cands, res.Relaxed = Rerank(cands, p.art.ItemMeta, p.cfg.Rerank, k)
	})

	res.Items = cands
	res.Timings.Total = p.now().Sub(start)
	res.OverBudget = res.Timings.Total > p.cfg.Budget
	return res
}
