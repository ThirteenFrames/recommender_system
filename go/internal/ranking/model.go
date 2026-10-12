package ranking

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
)

// Model evaluates a LightGBM binary model from its JSON dump (Booster.dump_model()).
//
// Why not github.com/dmitryikh/leaves: it only reads LightGBM's v3 text format, and
// LightGBM 4.x writes v4. Scoring a tree ensemble is small enough to own: walk each tree,
// sum the leaf values, apply the sigmoid. Decisions follow LightGBM's NumericalDecision,
// including its missing-value rules. Categorical splits are not supported (none are used).
type Model struct {
	trees   [][]node // each tree flattened; node 0 is the root
	sigmoid float64
}

type node struct {
	leaf        bool
	value       float64 // leaf output
	feature     int
	threshold   float64
	defaultLeft bool
	missing     string // "None", "Zero" or "NaN"
	left, right int    // child indexes within the tree
}

// LoadModel reads a JSON model dump and checks it was trained on FeatureNames.
func LoadModel(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("ranking: %w", err)
	}
	var dump struct {
		Objective    string   `json:"objective"`
		FeatureNames []string `json:"feature_names"`
		TreeInfo     []struct {
			TreeStructure json.RawMessage `json:"tree_structure"`
		} `json:"tree_info"`
	}
	if err := json.Unmarshal(b, &dump); err != nil {
		return nil, fmt.Errorf("ranking: %s: %w", path, err)
	}
	if !slices.Equal(dump.FeatureNames, FeatureNames) {
		return nil, fmt.Errorf("ranking: model features %v, serving builds %v; retrain", dump.FeatureNames, FeatureNames)
	}
	fields := strings.Fields(dump.Objective)
	if len(fields) == 0 || fields[0] != "binary" {
		return nil, fmt.Errorf("ranking: objective %q, want binary", dump.Objective)
	}
	m := &Model{sigmoid: 1}
	for _, f := range fields[1:] {
		if v, ok := strings.CutPrefix(f, "sigmoid:"); ok {
			if m.sigmoid, err = strconv.ParseFloat(v, 64); err != nil {
				return nil, fmt.Errorf("ranking: objective %q: %w", dump.Objective, err)
			}
		}
	}
	for i, t := range dump.TreeInfo {
		var flat []node
		if _, err := flatten(t.TreeStructure, &flat); err != nil {
			return nil, fmt.Errorf("ranking: tree %d: %w", i, err)
		}
		m.trees = append(m.trees, flat)
	}
	return m, nil
}

// NTrees is the number of boosting rounds in the model.
func (m *Model) NTrees() int { return len(m.trees) }

// Truncated returns the model's first n trees - the same as LightGBM's
// predict(num_iteration=n). cmd/benchranker uses it for the cost-vs-size curve.
func (m *Model) Truncated(n int) *Model {
	return &Model{trees: m.trees[:min(n, len(m.trees))], sigmoid: m.sigmoid}
}

// Predict returns the positive-class probability for one feature vector.
func (m *Model) Predict(x []float64) float64 {
	raw := 0.0
	for _, t := range m.trees {
		i := 0
		for !t[i].leaf {
			if t[i].goLeft(x[t[i].feature]) {
				i = t[i].left
			} else {
				i = t[i].right
			}
		}
		raw += t[i].value
	}
	return 1 / (1 + math.Exp(-m.sigmoid*raw))
}

// goLeft mirrors LightGBM's NumericalDecision.
func (n *node) goLeft(v float64) bool {
	if math.IsNaN(v) && n.missing != "NaN" {
		v = 0
	}
	if (n.missing == "Zero" && math.Abs(v) <= 1e-35) || (n.missing == "NaN" && math.IsNaN(v)) {
		return n.defaultLeft
	}
	return v <= n.threshold
}

// flatten appends the subtree in raw to flat and returns its index.
func flatten(raw json.RawMessage, flat *[]node) (int, error) {
	var n struct {
		LeafValue    *float64        `json:"leaf_value"`
		SplitFeature int             `json:"split_feature"`
		Threshold    json.RawMessage `json:"threshold"`
		DecisionType string          `json:"decision_type"`
		DefaultLeft  bool            `json:"default_left"`
		MissingType  string          `json:"missing_type"`
		Left         json.RawMessage `json:"left_child"`
		Right        json.RawMessage `json:"right_child"`
	}
	if err := json.Unmarshal(raw, &n); err != nil {
		return 0, err
	}
	idx := len(*flat)
	if n.LeafValue != nil {
		*flat = append(*flat, node{leaf: true, value: *n.LeafValue})
		return idx, nil
	}
	if n.DecisionType != "<=" {
		return 0, fmt.Errorf("decision type %q not supported (categorical split?)", n.DecisionType)
	}
	threshold, err := strconv.ParseFloat(strings.Trim(string(n.Threshold), `"`), 64)
	if err != nil {
		return 0, fmt.Errorf("threshold %s: %w", n.Threshold, err)
	}
	*flat = append(*flat, node{feature: n.SplitFeature, threshold: threshold, defaultLeft: n.DefaultLeft, missing: n.MissingType})
	left, err := flatten(n.Left, flat)
	if err != nil {
		return 0, err
	}
	right, err := flatten(n.Right, flat)
	if err != nil {
		return 0, err
	}
	(*flat)[idx].left, (*flat)[idx].right = left, right
	return idx, nil
}
