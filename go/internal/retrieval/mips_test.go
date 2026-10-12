package retrieval

import (
	"math/rand"
	"testing"
)

func TestMIPSTransformPreservesInnerProductOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	items := randomEmbeddings(rng, 300, 8)
	for i := range items.Data { // vary norms, which is what breaks naive L2 search
		items.Data[i] *= float32(1 + i/8%5)
	}
	aug := MIPSItems(items)
	for q := 0; q < 30; q++ {
		query := randomEmbeddings(rng, 1, 8).Row(0)
		qa := append(append([]float32{}, query...), 0)
		bestIP, bestL2 := 0, 0
		for i := 0; i < items.N; i++ {
			if dot(query, items.Row(i)) > dot(query, items.Row(bestIP)) {
				bestIP = i
			}
			if l2(qa, aug[i]) < l2(qa, aug[bestL2]) {
				bestL2 = i
			}
		}
		if bestIP != bestL2 {
			t.Fatalf("query %d: max inner product item %d, nearest L2 item %d", q, bestIP, bestL2)
		}
	}
}

func l2(a, b []float32) float32 {
	var s float32
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}
