package ranking

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ThirteenFrames/recommender_system/go/internal/artifacts"
	"github.com/ThirteenFrames/recommender_system/go/internal/features"
	"github.com/ThirteenFrames/recommender_system/go/internal/pipeline"
	"github.com/ThirteenFrames/recommender_system/go/internal/retrieval"
)

// A two-tree model over FeatureNames, written by hand:
//
//	tree 0: views_5m (0) <= 2.5 ? -1 : +1, missing "NaN" with default right
//	tree 1: duration_s (12) <= 30 ? +0.5 : -0.5, missing "Zero" with default left
const toyModel = `{
  "objective": "binary sigmoid:1",
  "feature_names": FEATURES,
  "tree_info": [
    {"tree_structure": {"split_feature": 0, "threshold": 2.5, "decision_type": "<=", "default_left": false,
      "missing_type": "NaN", "left_child": {"leaf_value": -1}, "right_child": {"leaf_value": 1}}},
    {"tree_structure": {"split_feature": 12, "threshold": 30, "decision_type": "<=", "default_left": true,
      "missing_type": "Zero", "left_child": {"leaf_value": 0.5}, "right_child": {"leaf_value": -0.5}}}
  ]
}`

func writeModel(t *testing.T, body string) string {
	t.Helper()
	names, _ := json.Marshal(FeatureNames)
	p := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(p, []byte(strings.Replace(body, "FEATURES", string(names), 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func TestModelFollowsLightGBMDecisions(t *testing.T) {
	m, err := LoadModel(writeModel(t, toyModel))
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float64, len(FeatureNames))
	for _, tc := range []struct {
		views, duration float64
		raw             float64
	}{
		{1, 10, -1 + 0.5},         // left, left
		{5, 60, 1 - 0.5},          // right, right
		{math.NaN(), 60, 1 - 0.5}, // NaN goes to the default (right)
		{1, 0, -1 + 0.5},          // zero with missing "Zero" goes to the default (left)
		{1, math.NaN(), -1 + 0.5}, // NaN under missing "Zero" is treated as 0 -> default left
		{2.5, 30, -1 + 0.5},       // thresholds are inclusive (<=)
	} {
		x[0], x[12] = tc.views, tc.duration
		if got, want := m.Predict(x), sigmoid(tc.raw); math.Abs(got-want) > 1e-12 {
			t.Errorf("views=%v duration=%v: %v, want %v", tc.views, tc.duration, got, want)
		}
	}
}

func TestLoadRejectsModelForOtherFeatures(t *testing.T) {
	body := strings.Replace(toyModel, "FEATURES", `["a","b"]`, 1)
	p := filepath.Join(t.TempDir(), "model.json")
	os.WriteFile(p, []byte(body), 0o644)
	if _, err := LoadModel(p); err == nil || !strings.Contains(err.Error(), "retrain") {
		t.Fatalf("got %v, want a feature-mismatch error", err)
	}
}

type fakeItems map[int32]features.ItemFeatures

func (f fakeItems) Items(_ context.Context, ids []int32, _ int64) ([]features.ItemFeatures, error) {
	out := make([]features.ItemFeatures, len(ids))
	for i, id := range ids {
		out[i] = f[id]
	}
	return out, nil
}

func TestRankerOrdersByPredictedProbability(t *testing.T) {
	m, err := LoadModel(writeModel(t, toyModel))
	if err != nil {
		t.Fatal(err)
	}
	// Same user for all; only duration differs: short videos (<= 30 s) score higher.
	meta := []artifacts.ItemMeta{{DurationMS: 120_000}, {DurationMS: 10_000}, {DurationMS: 60_000}}
	r := NewRanker(m, fakeItems{}, meta)
	got, err := r.Rank(context.Background(), 0, pipeline.UserContext{},
		[]retrieval.Candidate{{ItemID: 0}, {ItemID: 1}, {ItemID: 2}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].ItemID != 1 || got[1].ItemID != 0 || got[2].ItemID != 2 {
		t.Fatalf("order %v, want item 1 first, then 0 and 2 in their incoming order", got)
	}
}

// TestParityWithPython reproduces the Python ranker's probabilities on exported rows.
func TestParityWithPython(t *testing.T) {
	dir := filepath.Join("..", "..", "..", "artifacts", "serving")
	b, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Skip("no exported artifacts; run python/scripts/export_artifacts.py")
	}
	var manifest struct {
		RankerParity []struct {
			X []float64 `json:"x"`
			P float64   `json:"p"`
		} `json:"ranker_parity"`
	}
	if err := json.Unmarshal(b, &manifest); err != nil {
		t.Fatal(err)
	}
	if len(manifest.RankerParity) == 0 {
		t.Skip("no ranker exported; run python/scripts/train_ranker.py, then export_artifacts.py")
	}
	m, err := LoadModel(filepath.Join(dir, "ranker.json"))
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for i, c := range manifest.RankerParity {
		d := math.Abs(m.Predict(c.X) - c.P)
		worst = math.Max(worst, d)
		if d > 1e-9 {
			t.Errorf("row %d: Go %.12f, Python %.12f", i, m.Predict(c.X), c.P)
		}
	}
	t.Logf("%d rows, %d trees, max |Go - Python| = %.2e", len(manifest.RankerParity), m.NTrees(), worst)
}
