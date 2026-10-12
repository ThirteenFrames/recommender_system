// Package pipeline runs the recommendation funnel: features -> retrieve -> pre-rank -> rank
// -> re-rank, within a latency budget.
//
// The features stage reads the user's real-time features and seen set from the feature
// store under a short timeout; if the store is slow or down, the stage is skipped and the
// request is served without seen-filtering (graceful degradation, never an error).
//
// Budget enforcement is at stage boundaries: before each optional stage (pre-rank, rank),
// the pipeline checks the time left and skips the stage if less than its reserve remains,
// passing the candidates through in their current order. Retrieval and re-rank always run.
// A request that still ends over budget is flagged, not cut off mid-stage.
package pipeline

import (
	"context"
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
	FeatureTimeout time.Duration // give up on the feature store after this long
	MaxOverfetch   int           // extra candidates retrieved to survive seen-filtering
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
		FeatureTimeout: 5 * time.Millisecond,
		MaxOverfetch:   500,
	}
}

type Pipeline struct {
	art       *artifacts.Artifacts
	retriever retrieval.Retriever
	ranker    Ranker
	features  FeatureSource // nil: no feature store
	cfg       Config
	now       func() time.Time // injectable for tests
}

// New builds a pipeline; features may be nil to serve without the feature store.
func New(art *artifacts.Artifacts, retriever retrieval.Retriever, ranker Ranker, features FeatureSource, cfg Config) *Pipeline {
	return &Pipeline{art: art, retriever: retriever, ranker: ranker, features: features, cfg: cfg, now: clock.Now}
}

// Timings are per-stage wall times; a skipped stage reports 0.
type Timings struct {
	Features, Retrieve, Prerank, Rank, Rerank, Total time.Duration
}

type Result struct {
	Source     string // "mf" or "popularity"
	Items      []retrieval.Candidate
	Timings    Timings
	Skipped    []string // optional stages skipped to stay within budget
	OverBudget bool
	Relaxed    int // re-rank positions filled by relaxing a rule
	Filtered   int // retrieved candidates dropped because the user has seen them
	User       UserContext
}

// Recommend returns a feed of k items for the user.
func (p *Pipeline) Recommend(ctx context.Context, userID, k int) Result {
	start := p.now()
	deadline := start.Add(p.cfg.Budget)
	var res Result
	stage := func(d *time.Duration, f func()) {
		t := p.now()
		f()
		*d = p.now().Sub(t)
	}

	featuresOK := p.features == nil // no store configured: nothing to be missing
	if p.features != nil {
		var err error
		stage(&res.Timings.Features, func() {
			fctx, cancel := context.WithTimeout(ctx, p.cfg.FeatureTimeout)
			defer cancel()
			res.User, err = p.features.Fetch(fctx, userID)
		})
		if err != nil {
			res.Skipped = append(res.Skipped, "features")
			res.User = UserContext{}
		}
		featuresOK = err == nil && res.User.AsOf > 0
	}

	var cands []retrieval.Candidate
	stage(&res.Timings.Retrieve, func() {
		// Fetch enough extra to still have RetrieveK after dropping seen videos.
		want := p.cfg.RetrieveK + min(len(res.User.Seen), p.cfg.MaxOverfetch)
		if p.art.Known[userID] {
			res.Source = "mf"
			cands = p.retriever.Retrieve(p.art.Users.Row(userID), want)
		} else {
			res.Source = "popularity"
			pop := p.art.Popularity
			cands = make([]retrieval.Candidate, min(want, len(pop.Items)))
			for i := range cands {
				cands[i] = retrieval.Candidate{ItemID: pop.Items[i], Score: float32(pop.Scores[i])}
			}
		}
		if len(res.User.Seen) > 0 {
			kept := cands[:0]
			for _, c := range cands {
				if _, seen := res.User.Seen[c.ItemID]; !seen {
					kept = append(kept, c)
				}
			}
			res.Filtered = len(cands) - len(kept)
			cands = kept
		}
		cands = cands[:min(p.cfg.RetrieveK, len(cands))]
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

	// The ranker scores real-time features. Without them it would score all-zero vectors
	// and reorder by static features alone, silently; keep the pre-rank order instead.
	if !featuresOK || deadline.Sub(p.now()) < p.cfg.RankReserve {
		res.Skipped = append(res.Skipped, "rank")
	} else {
		var err error
		stage(&res.Timings.Rank, func() {
			rctx, cancel := context.WithTimeout(ctx, p.cfg.FeatureTimeout) // bounds the item-feature read
			defer cancel()
			var ranked []retrieval.Candidate
			if ranked, err = p.ranker.Rank(rctx, userID, res.User, cands); err == nil {
				cands = ranked
			}
		})
		if err != nil {
			res.Skipped = append(res.Skipped, "rank")
		}
	}

	stage(&res.Timings.Rerank, func() {
		cands, res.Relaxed = Rerank(cands, p.art.ItemMeta, p.cfg.Rerank, k)
	})

	res.Items = cands
	res.Timings.Total = p.now().Sub(start)
	res.OverBudget = res.Timings.Total > p.cfg.Budget
	return res
}
