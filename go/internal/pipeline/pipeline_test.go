package pipeline

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

func cands(ids ...int32) []retrieval.Candidate {
	out := make([]retrieval.Candidate, len(ids))
	for i, id := range ids {
		out[i] = retrieval.Candidate{ItemID: id, Score: float32(len(ids) - i)}
	}
	return out
}

func ids(cs []retrieval.Candidate) []int32 {
	out := make([]int32, len(cs))
	for i, c := range cs {
		out[i] = c.ItemID
	}
	return out
}

func TestRerankCapsAuthorsAndSpreadsTags(t *testing.T) {
	meta := []artifacts.ItemMeta{
		{AuthorID: 1, Tags: []int{7}}, // 0
		{AuthorID: 1, Tags: []int{8}}, // 1
		{AuthorID: 1, Tags: []int{9}}, // 2: third video by author 1
		{AuthorID: 2, Tags: []int{7}}, // 3: third tag-7 in a row
		{AuthorID: 3, Tags: []int{7}}, // 4
		{AuthorID: 4, Tags: nil},      // 5: no tag, never constrained by tags
	}
	rules := RerankRules{MaxPerAuthor: 2, TagWindow: 3, MaxTagInWindow: 1}
	got, relaxed := Rerank(cands(0, 3, 4, 1, 2, 5), meta, rules, 6)
	// Each position looks back 2 (window 3, at most 1 per tag):
	//   pos0: 0.
	//   pos1: 3, 4 are tag 7 like 0 -> 1.
	//   pos2: 3, 4 still see 0; 2 is author 1's third -> 5 (no tag).
	//   pos3: window [1, 5] -> 3.
	//   pos4: 4 sees 3, 2 capped -> relax, take 4.
	//   pos5: 2 capped -> relax, take 2.
	if want := []int32{0, 1, 5, 3, 4, 2}; !reflect.DeepEqual(ids(got), want) {
		t.Fatalf("got %v, want %v", ids(got), want)
	}
	if relaxed != 2 {
		t.Fatalf("relaxed = %d, want 2", relaxed)
	}
}

func TestRerankWithoutConflictsKeepsOrder(t *testing.T) {
	meta := []artifacts.ItemMeta{{AuthorID: 1, Tags: []int{1}}, {AuthorID: 2, Tags: []int{2}}, {AuthorID: 3, Tags: []int{3}}}
	got, relaxed := Rerank(cands(2, 0, 1), meta, DefaultRerankRules, 2)
	if !reflect.DeepEqual(ids(got), []int32{2, 0}) || relaxed != 0 {
		t.Fatalf("got %v relaxed %d", ids(got), relaxed)
	}
}

// fakeClock advances only when told to, so budget decisions are deterministic.
type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time { return c.t }

type slowRetriever struct {
	inner retrieval.Retriever
	clock *fakeClock
	took  time.Duration
}

func (s slowRetriever) Retrieve(q []float32, k int) []retrieval.Candidate {
	s.clock.t = s.clock.t.Add(s.took)
	return s.inner.Retrieve(q, k)
}

func tinyArtifacts() *artifacts.Artifacts {
	items := &artifacts.Embeddings{N: 4, Dim: 1, Data: []float32{4, 3, 2, 1}}
	return &artifacts.Artifacts{
		Users:      &artifacts.Embeddings{N: 2, Dim: 1, Data: []float32{1, 1}},
		Items:      items,
		Known:      []bool{true, false},
		Popularity: artifacts.Popularity{Items: []int32{3, 2, 1, 0}, Scores: []int{9, 8, 7, 6}},
		PopCount:   []float32{6, 7, 8, 9},
		ItemMeta:   []artifacts.ItemMeta{{AuthorID: 1}, {AuthorID: 2}, {AuthorID: 3}, {AuthorID: 4}},
	}
}

func TestPipelineSkipsOptionalStagesWhenBudgetRunsOut(t *testing.T) {
	art := tinyArtifacts()
	clock := &fakeClock{t: time.Unix(0, 0)}
	cfg := Config{RetrieveK: 4, PrerankK: 3, PrerankWeight: 10, Budget: 50 * time.Millisecond,
		PrerankReserve: 5 * time.Millisecond, RankReserve: 10 * time.Millisecond, Rerank: DefaultRerankRules}

	for _, tc := range []struct {
		took    time.Duration
		skipped []string
		items   []int32
	}{
		{took: time.Millisecond, skipped: nil, items: []int32{3, 2}},                   // pre-rank's popularity term reorders
		{took: 42 * time.Millisecond, skipped: []string{"rank"}, items: []int32{3, 2}}, // 8ms left: pre-rank yes, rank no
		{took: 46 * time.Millisecond, skipped: []string{"prerank", "rank"}, items: []int32{0, 1}},
	} {
		p := New(art, slowRetriever{retrieval.NewExact(art.Items), clock, tc.took}, Passthrough{}, nil, cfg)
		p.now = clock.now
		res := p.Recommend(context.Background(), 0, 2)
		if !reflect.DeepEqual(res.Skipped, tc.skipped) || !reflect.DeepEqual(ids(res.Items), tc.items) {
			t.Errorf("retrieve took %v: skipped %v items %v, want %v %v", tc.took, res.Skipped, ids(res.Items), tc.skipped, tc.items)
		}
		if res.OverBudget {
			t.Errorf("retrieve took %v: flagged over budget", tc.took)
		}
	}
}

func TestPipelineColdUserGetsPopularity(t *testing.T) {
	art := tinyArtifacts()
	p := New(art, retrieval.NewExact(art.Items), Passthrough{}, nil, Config{RetrieveK: 4, PrerankK: 4,
		Budget: time.Second, Rerank: DefaultRerankRules})
	res := p.Recommend(context.Background(), 1, 3)
	if res.Source != "popularity" || !reflect.DeepEqual(ids(res.Items), []int32{3, 2, 1}) {
		t.Fatalf("got %s %v", res.Source, ids(res.Items))
	}
}

type fakeStore struct {
	uc  UserContext
	err error
}

func (f fakeStore) Fetch(context.Context, int) (UserContext, error) { return f.uc, f.err }

func TestSeenItemsAreFilteredWithOverfetch(t *testing.T) {
	art := tinyArtifacts()
	cfg := Config{RetrieveK: 2, PrerankK: 2, Budget: time.Second, FeatureTimeout: time.Second,
		MaxOverfetch: 10, Rerank: DefaultRerankRules}
	seen := UserContext{Seen: map[int32]struct{}{0: {}, 3: {}}}
	for _, user := range []int{0, 1} { // warm (exact retrieval) and cold (popularity)
		p := New(art, retrieval.NewExact(art.Items), Passthrough{}, fakeStore{uc: seen}, cfg)
		res := p.Recommend(context.Background(), user, 2)
		if len(res.Items) != 2 || res.Filtered != 2 {
			t.Fatalf("user %d: items %v filtered %d, want 2 unseen items and 2 filtered", user, ids(res.Items), res.Filtered)
		}
		for _, c := range res.Items {
			if c.ItemID == 0 || c.ItemID == 3 {
				t.Fatalf("user %d: seen item %d served", user, c.ItemID)
			}
		}
	}
}

func TestFeatureStoreFailureDegradesInsteadOfFailing(t *testing.T) {
	art := tinyArtifacts()
	cfg := Config{RetrieveK: 4, PrerankK: 4, Budget: time.Second, FeatureTimeout: time.Second, Rerank: DefaultRerankRules}
	p := New(art, retrieval.NewExact(art.Items), Passthrough{}, fakeStore{err: errors.New("redis down")}, cfg)
	res := p.Recommend(context.Background(), 0, 3)
	if !reflect.DeepEqual(res.Skipped, []string{"features", "rank"}) || len(res.Items) != 3 {
		t.Fatalf("skipped %v items %v", res.Skipped, ids(res.Items))
	}
}

// reverseRanker reverses the order, so a test can tell whether ranking ran.
type reverseRanker struct{}

func (reverseRanker) Rank(_ context.Context, _ int, _ UserContext, c []retrieval.Candidate) ([]retrieval.Candidate, error) {
	out := make([]retrieval.Candidate, len(c))
	for i := range c {
		out[i] = c[len(c)-1-i]
	}
	return out, nil
}

func TestRankNeedsRealTimeFeatures(t *testing.T) {
	art := tinyArtifacts()
	cfg := Config{RetrieveK: 4, PrerankK: 4, Budget: time.Second, FeatureTimeout: time.Second,
		Rerank: RerankRules{MaxPerAuthor: 9, TagWindow: 1, MaxTagInWindow: 9}}
	for _, tc := range []struct {
		name    string
		store   fakeStore
		ranked  bool
		skipped []string
	}{
		{"features ok", fakeStore{uc: UserContext{AsOf: 1}}, true, nil},
		{"store failed", fakeStore{err: errors.New("timeout")}, false, []string{"features", "rank"}},
		{"no watermark", fakeStore{uc: UserContext{}}, false, []string{"rank"}},
	} {
		p := New(art, retrieval.NewExact(art.Items), reverseRanker{}, tc.store, cfg)
		res := p.Recommend(context.Background(), 1, 4) // cold user: popularity order 3,2,1,0
		got := ids(res.Items)
		if ranked := got[0] == 0; ranked != tc.ranked || !reflect.DeepEqual(res.Skipped, tc.skipped) {
			t.Errorf("%s: items %v skipped %v, want ranked=%v skipped %v", tc.name, got, res.Skipped, tc.ranked, tc.skipped)
		}
	}
}

// TestPrerankParityWithPython checks Go's pre-rank reproduces Python's on exported users.
func TestPrerankParityWithPython(t *testing.T) {
	dir := filepath.Join("..", "..", "..", "artifacts", "serving")
	if _, err := os.Stat(filepath.Join(dir, "manifest.json")); err != nil {
		t.Skip("no exported artifacts; run python/scripts/export_artifacts.py")
	}
	art, err := artifacts.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	cfg := art.Manifest.Prerank
	r := retrieval.NewExact(art.Items)
	for _, pc := range art.Manifest.ParityChecks {
		user := art.Users.Row(pc.UserID)
		got := Prerank(user, r.Retrieve(user, cfg.RetrieveK), art.Items, art.PopCount, cfg.WeightLogPop, len(pc.PrerankItems))
		if !reflect.DeepEqual(ids(got), pc.PrerankItems) {
			t.Errorf("user %d: Go %v, Python %v", pc.UserID, ids(got), pc.PrerankItems)
		}
	}
}
