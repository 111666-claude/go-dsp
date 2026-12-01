package analysis

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"
)

// shiftRightCopy returns a copy of in shifted right by d samples: out[i] is
// in[i-d], so d > 0 moves the signal to later indices (right shift) and d < 0
// moves it earlier (left shift). Samples that fall outside the source are zero,
// exactly as a finite recording's padded edges behave.
func shiftRightCopy(in []float64, d int) []float64 {
	out := make([]float64, len(in))
	for i := range in {
		if j := i - d; j >= 0 && j < len(in) {
			out[i] = in[j]
		}
	}
	return out
}

// pulseSequence is the fixed aperiodic pulse train used by the acceptance
// check: unit impulses at irregular (non-periodic) positions, so its
// autocorrelation has one sharp peak instead of period repeats.
func pulseSequence(n int, positions []int) []float64 {
	p := make([]float64, n)
	for _, pos := range positions {
		p[pos] = 1
	}
	return p
}

// assertAlignedRelation checks that over the cropped overlap cb[k] follows
// pol*gain*ca[k] sample for sample.
func assertAlignedRelation(t *testing.T, ca, cb []float64, pol int, gain, tol float64) {
	t.Helper()
	if len(ca) != len(cb) {
		t.Fatalf("crop lengths differ: %d vs %d", len(ca), len(cb))
	}
	sign := float64(pol)
	for k := range ca {
		want := sign * gain * ca[k]
		if math.Abs(cb[k]-want) > tol {
			t.Fatalf("crops misalign at k=%d: a=%v b=%v, want b~=%v", k, ca[k], cb[k], want)
		}
	}
}

// TestEstimateDelayPulseShiftSevenInverted is the task's acceptance scenario:
// a fixed non-periodic pulse sequence is shifted right by seven samples and
// inverted in the second channel. The signed offset must be +7 under the
// documented convention (B lags A), the polarity must read -1, and cropping
// the returned overlap must make the two channels line up exactly.
func TestEstimateDelayPulseShiftSevenInverted(t *testing.T) {
	const n = 256
	positions := []int{2, 11, 29, 47, 83, 109, 151, 178, 211, 244}
	a := pulseSequence(n, positions)

	b := shiftRightCopy(a, 7) // right shift by 7 ...
	for i := range b {
		b[i] = -b[i] // ... and invert
	}

	est, err := EstimateDelay(a, b, 64)
	if err != nil {
		t.Fatalf("EstimateDelay returned error: %v", err)
	}
	t.Logf("offset=%d confidence=%.6f correlation=%.6f polarity=%d gain=%.4f status=%s candidates=%+v",
		est.Offset, est.Confidence, est.Correlation, est.Polarity, est.Gain, est.Status, est.Candidates)

	if est.Offset != +7 {
		t.Errorf("Offset = %+d, want +7 (B is A right-shifted by 7)", est.Offset)
	}
	if !est.Reliable || est.Status != DelayOK {
		t.Errorf("estimate not reliable: status=%s reliable=%v notes=%v", est.Status, est.Reliable, est.Notes)
	}
	if est.Polarity != -1 {
		t.Errorf("Polarity = %d, want -1 (B is inverted)", est.Polarity)
	}
	if math.Abs(est.Gain-1) > 1e-9 {
		t.Errorf("Gain = %.6f, want 1", est.Gain)
	}
	if est.Confidence < 0.9999 {
		t.Errorf("Confidence = %.6f, want ~1 for an exact shifted inverted copy", est.Confidence)
	}
	// The maximal overlap at +7 drops the seven right-edge samples of A and
	// the seven left padding samples of B.
	if want := (DelayOverlap{AStart: 0, AEnd: n - 7, BStart: 7, BEnd: n}); est.Overlap != want {
		t.Errorf("Overlap = %+v, want %+v", est.Overlap, want)
	}

	ca, cb := est.Align(a, b)
	if len(ca) != n-7 || len(cb) != n-7 {
		t.Fatalf("aligned crops have lengths %d and %d, want %d", len(ca), len(cb), n-7)
	}
	// After cropping, b is exactly the negation of a over every aligned pair.
	for k := range ca {
		if ca[k] != -cb[k] {
			t.Fatalf("crops do not align modulo polarity at k=%d: a=%v b=%v", k, ca[k], cb[k])
		}
	}
	assertAlignedRelation(t, ca, cb, -1, 1, 1e-12)
}

// TestAlignDelayEntry exercises the one-call alignment entry and confirms it
// returns the same verdict plus crops the caller can fold together.
func TestAlignDelayEntry(t *testing.T) {
	const n = 128
	a := pulseSequence(n, []int{5, 20, 55, 90, 118})
	b := shiftRightCopy(a, 7)
	for i := range b {
		b[i] = -b[i]
	}
	est, ca, cb, err := AlignDelay(a, b, 32)
	if err != nil {
		t.Fatalf("AlignDelay returned error: %v", err)
	}
	if est.Offset != 7 || !est.Reliable {
		t.Fatalf("AlignDelay estimate = offset %+d status %s reliable %v", est.Offset, est.Status, est.Reliable)
	}
	if len(ca) != n-7 || len(cb) != n-7 {
		t.Fatalf("crops lengths %d/%d, want %d", len(ca), len(cb), n-7)
	}
	for k := range ca {
		if ca[k] != -cb[k] {
			t.Fatalf("crops misalign at k=%d", k)
		}
	}
}

// TestEstimateDelaySignAndGain checks both directions together with arbitrary
// gain and polarity: the sign of Offset follows which channel was shifted and
// Gain recovers the amplitude ratio.
func TestEstimateDelaySignAndGain(t *testing.T) {
	r := rand.New(rand.NewPCG(344, 7))
	const n = 1024
	a := make([]float64, n)
	for i := range a {
		a[i] = r.NormFloat64()
	}
	for _, tc := range []struct {
		name     string
		shift    int
		gain     float64
		polarity int
	}{
		{"right positive gain", 5, 0.7, +1},
		{"left inverted gain", -4, 1.3, -1},
		{"far right loud", 40, 2.5, +1},
		{"far left quiet inverted", -37, 0.25, -1},
		{"zero shift unity", 0, 1, +1},
		{"right inverted unity", 12, 1, -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			shifted := shiftRightCopy(a, tc.shift)
			b := make([]float64, n)
			for i := range b {
				b[i] = float64(tc.polarity) * tc.gain * shifted[i]
			}
			est, err := EstimateDelay(a, b, 64)
			if err != nil {
				t.Fatal(err)
			}
			if !est.Reliable || est.Status != DelayOK {
				t.Fatalf("status=%s reliable=%v notes=%v", est.Status, est.Reliable, est.Notes)
			}
			if est.Offset != tc.shift {
				t.Errorf("Offset = %+d, want %+d", est.Offset, tc.shift)
			}
			if est.Polarity != tc.polarity {
				t.Errorf("Polarity = %d, want %d", est.Polarity, tc.polarity)
			}
			if math.Abs(est.Gain-tc.gain) > 1e-9*math.Max(1, tc.gain) {
				t.Errorf("Gain = %.12f, want %.12f", est.Gain, tc.gain)
			}
			ca, cb := est.Align(a, b)
			wantLen := n - absInt(tc.shift)
			if len(ca) != wantLen || len(cb) != wantLen {
				t.Fatalf("crop length %d/%d, want %d", len(ca), len(cb), wantLen)
			}
			assertAlignedRelation(t, ca, cb, tc.polarity, tc.gain, 1e-8*math.Max(1, tc.gain))
		})
	}
}

// TestDelayOverlapUnequalLengths verifies the interval math when the channels
// have different lengths: the overlap must cover exactly the samples that have
// counterparts, and the longer channel's unmatched tail stays out.
func TestDelayOverlapUnequalLengths(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 23))
	noise := func(n int) []float64 {
		x := make([]float64, n)
		for i := range x {
			x[i] = r.NormFloat64()
		}
		return x
	}

	t.Run("A longer, B shorter, delay +7", func(t *testing.T) {
		const na, nb, d = 400, 260, 7
		a := noise(na)
		b := make([]float64, nb)
		for t := range nb {
			if j := t - d; j >= 0 && j < na {
				b[t] = a[j]
			}
		}
		est, err := EstimateDelay(a, b, 32)
		if err != nil {
			t.Fatal(err)
		}
		if est.Offset != d || !est.Reliable {
			t.Fatalf("offset=%+d status=%s notes=%v", est.Offset, est.Status, est.Notes)
		}
		want := DelayOverlap{AStart: 0, AEnd: nb - d, BStart: d, BEnd: nb}
		if est.Overlap != want {
			t.Errorf("Overlap=%+v want %+v", est.Overlap, want)
		}
		ca, cb := est.Overlap.Crop(a, b)
		assertAlignedRelation(t, ca, cb, +1, 1, 1e-12)
	})

	t.Run("B longer, A shorter, delay -5", func(t *testing.T) {
		const na, nb, d = 260, 400, -5
		a := noise(na)
		b := make([]float64, nb)
		for t := range nb {
			if j := t - d; j >= 0 && j < na { // t+5 into A
				b[t] = a[j]
			}
		}
		est, err := EstimateDelay(a, b, 32)
		if err != nil {
			t.Fatal(err)
		}
		if est.Offset != d || !est.Reliable {
			t.Fatalf("offset=%+d status=%s notes=%v", est.Offset, est.Status, est.Notes)
		}
		want := DelayOverlap{AStart: -d, AEnd: na, BStart: 0, BEnd: na + d}
		if est.Overlap != want {
			t.Errorf("Overlap=%+v want %+v", est.Overlap, want)
		}
		ca, cb := est.Overlap.Crop(a, b)
		assertAlignedRelation(t, ca, cb, +1, 1, 1e-12)
	})
}

// TestEstimateDelaySilence covers digital silence, a silent second channel and
// constant DC levels: none of them carries timing, so the verdict must be
// DelaySilent and Reliable false rather than an invented offset.
func TestEstimateDelaySilence(t *testing.T) {
	tone := make([]float64, 256)
	for i := range tone {
		tone[i] = 0.5 * math.Sin(2*math.Pi*float64((7*i)%256)/256)
	}
	for _, tc := range []struct {
		name string
		a, b []float64
	}{
		{"both zero", make([]float64, 256), make([]float64, 256)},
		{"B silent", tone, make([]float64, 256)},
		{"A silent", make([]float64, 256), tone},
		{"constant DC", repeat(0.3, 256), repeat(-0.3, 256)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			est, err := EstimateDelay(tc.a, tc.b, 32)
			if err != nil {
				t.Fatalf("silence must be a result, not an error: %v", err)
			}
			if est.Reliable {
				t.Errorf("silent pair reported reliable offset %+d", est.Offset)
			}
			if est.Status != DelaySilent {
				t.Errorf("status=%s, want silent; notes=%v", est.Status, est.Notes)
			}
		})
	}
}

func repeat(v float64, n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = v
	}
	return x
}

// TestEstimateDelayPeriodicAmbiguity is the multi-peak case: a period-16 tone
// shifted by 7 correlates equally at lags 7, -9 and 23 (7 +/- one period).
// Inside MaxDelay=20 the peaks at +7 and -9 tie, so the estimate must be
// reported ambiguous even though the best offset still names a valid
// alignment of the periodic waveform.
func TestEstimateDelayPeriodicAmbiguity(t *testing.T) {
	const n, period, shift, maxDelay = 512, 16, 7, 20
	a := make([]float64, n)
	b := make([]float64, n)
	for i := range n {
		a[i] = math.Sin(2 * math.Pi * float64(i) / period)
		// Apply the shift through the periodic formula so no edge padding
		// breaks the period-repeat peaks.
		b[i] = math.Sin(2 * math.Pi * float64(i-shift) / period)
	}
	est, err := EstimateDelay(a, b, maxDelay)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("periodic candidates: %+v status=%s", est.Candidates, est.Status)
	if est.Reliable || est.Status != DelayAmbiguous {
		t.Fatalf("status=%s reliable=%v, want ambiguous; notes=%v", est.Status, est.Reliable, est.Notes)
	}
	offsets := map[int]bool{}
	for _, c := range est.Candidates {
		offsets[c.Offset] = true
	}
	if !offsets[shift] || !offsets[shift-period] {
		t.Errorf("candidates %v do not include the tied peaks %+d and %+d", offsets, shift, shift-period)
	}
}

// TestEstimateDelayPeriodicNarrowRange shows that periodicity alone is not
// ambiguity: with MaxDelay=2 around a one-sample shift, no period repeat lies
// in the search range and the unique peak is trusted.
func TestEstimateDelayPeriodicNarrowRange(t *testing.T) {
	const n, period, shift = 512, 16, 1
	a := make([]float64, n)
	b := make([]float64, n)
	for i := range n {
		a[i] = math.Sin(2 * math.Pi * float64(i) / period)
		b[i] = math.Sin(2 * math.Pi * float64(i-shift) / period)
	}
	est, err := EstimateDelay(a, b, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !est.Reliable || est.Offset != shift {
		t.Fatalf("offset=%+d status=%s reliable=%v notes=%v", est.Offset, est.Status, est.Reliable, est.Notes)
	}
}

// TestEstimateDelayTooShort checks the extremely-short-input branch: a handful
// of samples is not enough for the minimum overlap and must be reported, not
// confidently shifted.
func TestEstimateDelayTooShort(t *testing.T) {
	a := []float64{0.1, 0.2, 0.3}
	est, err := EstimateDelay(a, append([]float64(nil), a...), 10)
	if err != nil {
		t.Fatal(err)
	}
	if est.Reliable || est.Status != DelayTooShort {
		t.Fatalf("status=%s reliable=%v, want too-short; notes=%v", est.Status, est.Reliable, est.Notes)
	}
}

// TestEstimateDelayInvalidInputs pins the hard error contract for callers.
func TestEstimateDelayInvalidInputs(t *testing.T) {
	good := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	for _, tc := range []struct {
		name     string
		a, b     []float64
		maxDelay int
		want     error
	}{
		{"negative max delay", good, good, -1, ErrDelayMaxDelay},
		{"empty A", nil, good, 4, ErrDelayEmpty},
		{"empty B", good, []float64{}, 4, ErrDelayEmpty},
		{"NaN in A", []float64{1, 2, math.NaN(), 4}, good, 4, ErrDelayNonFinite},
		{"+Inf in B", good, []float64{1, 2, math.Inf(1), 4}, 4, ErrDelayNonFinite},
		{"-Inf in A", []float64{1, math.Inf(-1), 3, 4}, good, 4, ErrDelayNonFinite},
	} {
		t.Run(tc.name, func(t *testing.T) {
			est, err := EstimateDelay(tc.a, tc.b, tc.maxDelay)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err=%v, want wraps %v (est=%+v)", err, tc.want, est)
			}
			if est != nil {
				t.Fatalf("expected nil estimate on error, got %+v", est)
			}
		})
	}

	if _, _, _, err := AlignDelay(good, good, -2); !errors.Is(err, ErrDelayMaxDelay) {
		t.Errorf("AlignDelay error=%v, want ErrDelayMaxDelay", err)
	}
}

// TestEstimateDelayUnrelatedReportsWeak makes sure two independent signals do
// not produce a confident offset just because a peak exists among 2M+1 lags.
func TestEstimateDelayUnrelatedReportsWeak(t *testing.T) {
	r1 := rand.New(rand.NewPCG(1, 2))
	r2 := rand.New(rand.NewPCG(3, 4))
	const n = 2048
	a := make([]float64, n)
	b := make([]float64, n)
	for i := range a {
		a[i] = r1.NormFloat64()
		b[i] = r2.NormFloat64()
	}
	est, err := EstimateDelay(a, b, 64)
	if err != nil {
		t.Fatal(err)
	}
	if est.Reliable {
		t.Fatalf("unrelated signals reported reliable offset %+d confidence %.3f", est.Offset, est.Confidence)
	}
	if est.Status != DelayWeak {
		t.Errorf("status=%s, want weak; notes=%v", est.Status, est.Notes)
	}
	if est.Confidence >= MinDelayConfidence {
		t.Errorf("confidence %.3f above floor despite unrelated content", est.Confidence)
	}
}

// TestEstimateDelayIgnoresNonOverlapDecoys proves the search never treats
// samples outside the shift overlap as shared signal: a loud decoy in A's
// unmatched tail must not move the +7 peak or enter the aligned crop.
func TestEstimateDelayIgnoresNonOverlapDecoys(t *testing.T) {
	const n = 256
	clean := pulseSequence(n, []int{3, 17, 42, 78, 120, 167, 210})
	a := append([]float64(nil), clean...)
	a[252] = 100 // loud decoy in the seven samples A loses at offset +7

	b := shiftRightCopy(clean, 7)
	for i := range b {
		b[i] = -b[i]
	}

	est, err := EstimateDelay(a, b, 64)
	if err != nil {
		t.Fatal(err)
	}
	if est.Offset != 7 || !est.Reliable {
		t.Fatalf("offset=%+d status=%s notes=%v", est.Offset, est.Status, est.Notes)
	}
	if est.Overlap.AEnd != n-7 || est.Overlap.BStart != 7 {
		t.Fatalf("overlap %+v includes or excludes the wrong edge", est.Overlap)
	}
	ca, cb := est.Overlap.Crop(a, b)
	for k := range ca {
		if ca[k] != -cb[k] {
			t.Fatalf("decoy or padding entered the aligned crop at k=%d", k)
		}
	}
}

// TestDelayOverlapCropDefensive checks Crop on an out-of-range interval and the
// basic Length accounting.
func TestDelayOverlapCropDefensive(t *testing.T) {
	a := []float64{1, 2, 3, 4}
	b := []float64{10, 20, 30, 40}
	good := DelayOverlap{AStart: 0, AEnd: 3, BStart: 1, BEnd: 4}
	if good.Length() != 3 {
		t.Errorf("Length=%d want 3", good.Length())
	}
	ca, cb := good.Crop(a, b)
	if len(ca) != 3 || len(cb) != 3 || ca[2] != 3 || cb[2] != 40 {
		t.Errorf("unexpected crops ca=%v cb=%v", ca, cb)
	}
	for _, bad := range []DelayOverlap{
		{AStart: -1, AEnd: 2, BStart: 0, BEnd: 2},
		{AStart: 0, AEnd: 9, BStart: 0, BEnd: 2},
		{AStart: 2, AEnd: 1, BStart: 0, BEnd: 1},
		{AStart: 0, AEnd: 2, BStart: 0, BEnd: 9},
	} {
		if ca, cb := bad.Crop(a, b); ca != nil || cb != nil {
			t.Errorf("Crop(%+v) returned non-nil %v %v for invalid interval", bad, ca, cb)
		}
	}
	var nilEst *DelayEstimate
	if ca, cb := nilEst.Align(a, b); ca != nil || cb != nil {
		t.Error("nil DelayEstimate.Align must return nil slices")
	}
}

// TestEstimateDelayZeroMaxDelay pins the degenerate search range: MaxDelay=0
// searches only same-instant alignment and still reports polarity and a
// reliable zero offset for an exact copy (or inversion).
func TestEstimateDelayZeroMaxDelay(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 7))
	const n = 64
	a := make([]float64, n)
	inv := make([]float64, n)
	for i := range a {
		a[i] = r.NormFloat64()
		inv[i] = -2 * a[i]
	}
	for _, tc := range []struct {
		name     string
		b        []float64
		polarity int
		gain     float64
	}{
		{"identical", a, +1, 1},
		{"inverted gain two", inv, -1, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			est, err := EstimateDelay(a, tc.b, 0)
			if err != nil {
				t.Fatal(err)
			}
			if !est.Reliable || est.Offset != 0 {
				t.Fatalf("offset=%+d status=%s reliable=%v notes=%v", est.Offset, est.Status, est.Reliable, est.Notes)
			}
			if est.Polarity != tc.polarity || math.Abs(est.Gain-tc.gain) > 1e-9 {
				t.Errorf("polarity=%d gain=%v, want %d/%v", est.Polarity, est.Gain, tc.polarity, tc.gain)
			}
		})
	}
}

// TestDelayStatusString covers the status text used in logs and notes.
func TestDelayStatusString(t *testing.T) {
	want := map[DelayStatus]string{
		DelayOK: "ok", DelaySilent: "silent", DelayAmbiguous: "ambiguous",
		DelayWeak: "weak-correlation", DelayOutOfRange: "out-of-range", DelayTooShort: "too-short",
	}
	for status, text := range want {
		if got := status.String(); got != text {
			t.Errorf("%d.String() = %q, want %q", status, got, text)
		}
	}
}
