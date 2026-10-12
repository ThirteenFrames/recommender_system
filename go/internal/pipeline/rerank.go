package pipeline

import (
	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

// RerankRules are the feed-level policies applied after ranking.
type RerankRules struct {
	MaxPerAuthor   int // at most this many videos per author in the feed
	TagWindow      int // in any TagWindow consecutive positions...
	MaxTagInWindow int // ...at most this many videos share a primary tag
}

// DefaultRerankRules: in an MF top 50, one primary tag takes 37% of slots on average, so
// tag diversity binds; the author cap rarely does (6,510 authors for 7,583 videos).
var DefaultRerankRules = RerankRules{MaxPerAuthor: 2, TagWindow: 5, MaxTagInWindow: 2}

// Rerank greedily fills k positions: each position takes the best remaining candidate that
// breaks no rule. If none qualifies, it takes the best remaining one anyway, so the feed is
// always full; relaxed counts those positions. Freshness boosting is not implemented: all
// KuaiRand-Pure videos were uploaded within three days (see docs/DATA.md).
func Rerank(cands []retrieval.Candidate, meta []artifacts.ItemMeta, rules RerankRules, k int) (out []retrieval.Candidate, relaxed int) {
	k = min(k, len(cands))
	out = make([]retrieval.Candidate, 0, k)
	used := make([]bool, len(cands))
	perAuthor := map[int64]int{}

	allowed := func(c retrieval.Candidate) bool {
		m := meta[c.ItemID]
		if perAuthor[m.AuthorID] >= rules.MaxPerAuthor {
			return false
		}
		tag := m.PrimaryTag()
		if tag < 0 {
			return true
		}
		same := 0
		for i := max(0, len(out)-(rules.TagWindow-1)); i < len(out); i++ {
			if meta[out[i].ItemID].PrimaryTag() == tag {
				same++
			}
		}
		return same < rules.MaxTagInWindow
	}

	for len(out) < k {
		pick := -1
		for i, c := range cands {
			if !used[i] && allowed(c) {
				pick = i
				break
			}
		}
		if pick < 0 {
			for i := range cands {
				if !used[i] {
					pick = i
					break
				}
			}
			relaxed++
		}
		used[pick] = true
		out = append(out, cands[pick])
		perAuthor[meta[cands[pick].ItemID].AuthorID]++
	}
	return out, relaxed
}
