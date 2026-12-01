package dsp_test

import (
	"math"
	"math/cmplx"
	"testing"

	"samuelks.com/dsp"
)

// mpvCentroid returns the energy time-centroid sum(n*h[n]^2)/sum(h[n]^2),
// the sample index at which the tap energy is balanced. A linear-phase
// symmetric kernel sits at its center; a minimum-phase factor moves it toward 0.
func mpvCentroid(h []float64) float64 {
	var energy, moment float64
	for i, v := range h {
		e := v * v
		energy += e
		moment += float64(i) * e
	}
	return moment / energy
}

// mpvMagGrid evaluates |H(f)| at grid+1 evenly spaced frequencies in
// [0, 0.5] cycles per sample: the configurable measurement grid the task
// asks about, built with the public Freqz entry point.
func mpvMagGrid(h []float64, grid int) []float64 {
	f := make([]float64, grid+1)
	for i := range f {
		f[i] = 0.5 * float64(i) / float64(grid)
	}
	resp := dsp.Freqz(h, nil, f)
	m := make([]float64, len(resp))
	for i, z := range resp {
		m[i] = cmplx.Abs(z)
	}
	return m
}

func mpvMagMaxError(a, b []float64, grid int) (maxAbs, peak float64) {
	ma, mb := mpvMagGrid(a, grid), mpvMagGrid(b, grid)
	for i := range ma {
		if ma[i] > peak {
			peak = ma[i]
		}
		if d := math.Abs(ma[i] - mb[i]); d > maxAbs {
			maxAbs = d
		}
	}
	return maxAbs, peak
}

func mpvFinite(t *testing.T, g []float64) {
	t.Helper()
	for i, v := range g {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("tap %d is not finite: %v", i, v)
		}
	}
}

func mpvSymmetric(h []float64) bool {
	for i := range h {
		if h[i] != h[len(h)-1-i] {
			return false
		}
	}
	return true
}

// TestMinimumPhaseTapsFixedVector checks the task's fixed acceptance vector
// [0.2, 0.6, 0.2]: DC gain, magnitude error on a fine grid, the exact
// root-reflection values, centroid forward motion, and usability in FIRFilter.
func TestMinimumPhaseTapsFixedVector(t *testing.T) {
	h := []float64{0.2, 0.6, 0.2}
	g, err := dsp.MinimumPhaseTaps(h)
	if err != nil {
		t.Fatal(err)
	}
	if len(g) != len(h) {
		t.Fatalf("len = %d, want %d", len(g), len(h))
	}
	mpvFinite(t, g)

	want := []float64{0.523606797749979, 0.4, 0.076393202250021}
	for i := range want {
		if math.Abs(g[i]-want[i]) > 1e-9 {
			t.Errorf("g[%d] = %.12f, want %.12f", i, g[i], want[i])
		}
	}

	var dc float64
	for _, v := range g {
		dc += v
	}
	if math.Abs(dc-1) > 1e-9 {
		t.Errorf("DC gain = %.12f, want 1", dc)
	}

	maxAbs, peak := mpvMagMaxError(h, g, 2048)
	if maxAbs > 1e-8 {
		t.Errorf("magnitude max abs error = %.3e (peak %.3f), want < 1e-8", maxAbs, peak)
	}
	if rel := maxAbs / peak; rel > 1e-8 {
		t.Errorf("magnitude relative error = %.3e, want < 1e-8", rel)
	}

	ch, cg := mpvCentroid(h), mpvCentroid(g)
	t.Logf("fixed vector: g=%v DC=%.12f magMaxErr=%.3e centroid %.6f -> %.6f", g, dc, maxAbs, ch, cg)
	if math.Abs(ch-1) > 1e-12 {
		t.Errorf("original centroid = %v, want 1", ch)
	}
	if !(cg < 0.6) {
		t.Errorf("centroid did not move forward enough: %v -> %v", ch, cg)
	}

	// The result must be directly usable by the existing FIRFilter.
	f, err := dsp.NewFIRFilter(g)
	if err != nil {
		t.Fatal(err)
	}
	src := make([]float64, 2*len(g))
	src[0] = 1
	dst := make([]float64, len(src))
	f.Process(dst, src)
	for i := range g {
		if math.Abs(dst[i]-g[i]) > 1e-14 {
			t.Errorf("FIR impulse output[%d] = %v, want tap %v", i, dst[i], g[i])
		}
	}
	for i := len(g); i < len(dst); i++ {
		if dst[i] != 0 {
			t.Errorf("FIR impulse tail[%d] = %v, want 0", i, dst[i])
		}
	}

	// The alternate entry points return the same conversion.
	for _, ag := range [][]float64{
		mustMinPhase(t, dsp.MinimumPhase[float64], h),
		mustMinPhase(t, dsp.MinPhaseTaps[float64], h),
		mustMinPhase(t, dsp.MinimumPhaseFIR[float64], h),
	} {
		if len(ag) != len(g) {
			t.Fatalf("alias returned len %d, want %d", len(ag), len(g))
		}
		for i := range g {
			if ag[i] != g[i] {
				t.Errorf("alias result %v differs from primary %v", ag, g)
			}
		}
	}
}

// mustMinPhase calls a float64 minimum-phase entry point and fails the test on
// error, keeping the alias checks compact.
func mustMinPhase(t *testing.T, fn func([]float64) ([]float64, error), h []float64) []float64 {
	t.Helper()
	g, err := fn(h)
	if err != nil {
		t.Fatalf("alias call: %v", err)
	}
	return g
}

// TestMinimumPhaseTapsEdges covers the explicit pathology and shape cases.
func TestMinimumPhaseTapsEdges(t *testing.T) {
	// Illegal / unusable input must error and return no result.
	for _, bad := range [][]float64{
		nil,
		{},
		{0, 0, 0},
		{math.NaN(), 1},
		{1, math.Inf(1)},
		{1, math.Inf(-1)},
		{math.NaN()},
	} {
		g, err := dsp.MinimumPhaseTaps(bad)
		if err == nil {
			t.Errorf("MinimumPhaseTaps(%v) = %v, nil error; want error", bad, g)
		}
		if g != nil {
			t.Errorf("MinimumPhaseTaps(%v) returned non-nil %v with error", bad, g)
		}
	}

	// Unit impulse and single tap are unchanged (a gain has no phase).
	for _, in := range [][]float64{{1}, {0.5}, {1, 0, 0, 0}} {
		g, err := dsp.MinimumPhaseTaps(in)
		if err != nil {
			t.Fatalf("MinimumPhaseTaps(%v): %v", in, err)
		}
		if len(g) != len(in) || g[0] != in[0] {
			t.Errorf("MinimumPhaseTaps(%v) = %v", in, g)
		}
		for i := 1; i < len(in); i++ {
			if g[i] != 0 {
				t.Errorf("MinimumPhaseTaps(%v)[%d] = %v, want 0", in, i, g[i])
			}
		}
	}

	// Pure delay: the energy moves to tap 0 and the delay becomes trailing
	// zeros, with the flat magnitude preserved.
	for _, tc := range []struct {
		in   []float64
		want []float64
	}{
		{[]float64{0, 0, 1, 0, 0}, []float64{1, 0, 0, 0, 0}},
		{[]float64{0, 0, 1}, []float64{1, 0, 0}},
		{[]float64{0, 1, 0}, []float64{1, 0, 0}},
		{[]float64{0, 0, 0, 0.7}, []float64{0.7, 0, 0, 0}},
	} {
		g, err := dsp.MinimumPhaseTaps(tc.in)
		if err != nil {
			t.Fatalf("delay %v: %v", tc.in, err)
		}
		mpvFinite(t, g)
		for i := range tc.want {
			if math.Abs(g[i]-tc.want[i]) > 1e-12 {
				t.Errorf("delay %v -> %v, want %v", tc.in, g, tc.want)
			}
		}
		if maxAbs, peak := mpvMagMaxError(tc.in, g, 512); peak > 0 && maxAbs/peak > 1e-10 {
			t.Errorf("delay %v magnitude rel error %v", tc.in, maxAbs/peak)
		}
		if cg := mpvCentroid(g); cg != 0 {
			t.Errorf("delay %v centroid = %v, want 0", tc.in, cg)
		}
	}

	// Zeros on the unit circle are kept as nulls, not NaN'd or reflected
	// into something unrelated.
	for _, in := range [][]float64{
		{1, -1},           // zero at DC
		{1, 0, -1},        // zeros at DC and Nyquist
		{1, 2, 0, -2, -1}, // odd antisymmetric with a triple Nyquist root
		{1, -2, 1},        // double DC root
		{1, -0.999999},    // near-unit-circle root
	} {
		g, err := dsp.MinimumPhaseTaps(in)
		if err != nil {
			t.Fatalf("null-case %v: %v", in, err)
		}
		mpvFinite(t, g)
		maxAbs, peak := mpvMagMaxError(in, g, 1024)
		if maxAbs/peak > 1e-6 {
			t.Errorf("null-case %v -> %v: magnitude rel err %.3e", in, g, maxAbs/peak)
		}
	}

	// float32 taps go through the generic width and stay finite.
	g32, err := dsp.MinimumPhaseTaps([]float32{0.2, 0.6, 0.2})
	if err != nil {
		t.Fatal(err)
	}
	if len(g32) != 3 {
		t.Fatalf("float32 len = %d", len(g32))
	}
	var dc32 float64
	for _, v := range g32 {
		dc32 += float64(v)
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite float32 tap %v", v)
		}
	}
	if math.Abs(dc32-1) > 1e-5 {
		t.Errorf("float32 DC = %v, want ~1", dc32)
	}
}

// TestMinimumPhaseTapsSymmetricDesigns converts real linear-phase designs of
// both parities and several lengths: magnitude stays close on a fine grid and
// the energy centroid moves forward.
func TestMinimumPhaseTapsSymmetricDesigns(t *testing.T) {
	cases := []struct {
		n      int
		cutoff float64
		beta   float64
	}{
		{3, 0.2, 6},
		{4, 0.2, 6},
		{5, 0.15, 8},
		{15, 0.1, dsp.KaiserBeta(60)},
		{31, 0.2, dsp.KaiserBeta(60)},
		{31, 0.1, dsp.KaiserBeta(80)},
		{32, 0.15, dsp.KaiserBeta(60)},
		{63, 0.2, dsp.KaiserBeta(80)},
		{64, 0.1, dsp.KaiserBeta(60)},
	}
	for _, tc := range cases {
		h, err := dsp.LowPassFIR[float64](tc.n, tc.cutoff, tc.beta)
		if err != nil {
			t.Fatalf("design n=%d: %v", tc.n, err)
		}
		if !mpvSymmetric(h) {
			t.Fatalf("design n=%d is not symmetric", tc.n)
		}
		g, err := dsp.MinimumPhaseTaps(h)
		if err != nil {
			t.Fatalf("n=%d cutoff=%v beta=%v: %v", tc.n, tc.cutoff, tc.beta, err)
		}
		mpvFinite(t, g)
		maxAbs, peak := mpvMagMaxError(h, g, 1024)
		rel := maxAbs / peak
		ch, cg := mpvCentroid(h), mpvCentroid(g)
		t.Logf("n=%3d fc=%.2f beta=%.1f magRelErr=%.2e centroid %7.3f -> %7.3f",
			tc.n, tc.cutoff, tc.beta, rel, ch, cg)
		if rel > 2e-3 {
			t.Errorf("n=%d: magnitude relative error %.3e exceeds 2e-3", tc.n, rel)
		}
		if cg >= ch-0.25 {
			t.Errorf("n=%d: centroid did not move forward: %.3f -> %.3f", tc.n, ch, cg)
		}
	}
}

// TestMinimumPhaseTapsLargeKernels exercises the high-degree and long-kernel
// paths, including the O(N log N) cepstral route past the root-solver budget.
func TestMinimumPhaseTapsLargeKernels(t *testing.T) {
	for _, n := range []int{101, 128, 200} {
		h, err := dsp.LowPassFIR[float64](n, 0.1, dsp.KaiserBeta(60))
		if err != nil {
			t.Fatal(err)
		}
		g, err := dsp.MinimumPhaseTaps(h)
		if err != nil {
			t.Fatalf("n=%d: %v", n, err)
		}
		mpvFinite(t, g)
		maxAbs, peak := mpvMagMaxError(h, g, 512)
		rel := maxAbs / peak
		t.Logf("LP n=%d magRelErr=%.3e centroid %.2f -> %.2f",
			n, rel, mpvCentroid(h), mpvCentroid(g))
		if rel > 5e-3 {
			t.Errorf("n=%d: quality too poor: rel err %.3e", n, rel)
		}
		if cg, ch := mpvCentroid(g), mpvCentroid(h); cg >= ch*0.5 {
			t.Errorf("n=%d: centroid %.1f did not move forward enough from %.1f", n, cg, ch)
		}
	}

	// A long symmetric kernel (beyond the root-solver degree budget) runs the
	// cepstral path and still matches and moves the energy to the front.
	h, err := dsp.LowPassFIR[float64](4096, 0.15, 10)
	if err != nil {
		t.Fatal(err)
	}
	g, err := dsp.MinimumPhaseTaps(h)
	if err != nil {
		t.Fatalf("long kernel: %v", err)
	}
	mpvFinite(t, g)
	maxAbs, peak := mpvMagMaxError(h, g, 256)
	rel := maxAbs / peak
	t.Logf("long n=4096 magRelErr=%.3e centroid %.1f -> %.1f",
		rel, mpvCentroid(h), mpvCentroid(g))
	if rel > 5e-3 {
		t.Errorf("long kernel quality too poor: rel err %.3e", rel)
	}
	if cg, ch := mpvCentroid(g), mpvCentroid(h); cg >= ch*0.5 {
		t.Errorf("long kernel centroid %.1f did not move forward enough from %.1f", cg, ch)
	}
}
