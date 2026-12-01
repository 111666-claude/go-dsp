package dsp_test

import (
	"fmt"
	"log"

	"samuelks.com/dsp"
)

// MinimumPhaseTaps converts a symmetric linear-phase kernel into its
// same-length minimum-phase factor. The [0.2, 0.6, 0.2] tap set has its
// energy balanced on the center sample; the conversion keeps the magnitude
// response and DC gain while moving the energy toward the first tap, which is
// what shortens the playback delay without changing the timbre.
func ExampleMinimumPhaseTaps() {
	h := []float64{0.2, 0.6, 0.2}
	g, err := dsp.MinimumPhaseTaps(h)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("taps: %.6f %.6f %.6f\n", g[0], g[1], g[2])

	var dc, energy, moment float64
	for i, v := range g {
		dc += v
		e := v * v
		energy += e
		moment += float64(i) * e
	}
	fmt.Printf("DC gain: %.6f\n", dc)
	fmt.Printf("energy centroid: %.3f\n", moment/energy)
	// Output:
	// taps: 0.523607 0.400000 0.076393
	// DC gain: 1.000000
	// energy centroid: 0.390
}
