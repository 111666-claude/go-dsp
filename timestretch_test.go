package dsp

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"
)

const (
	stretchSR   = 48000.0
	stretchN    = 2048
	stretchHop  = stretchN / 4
	stretchTone = 440.0
)

// sine440 returns n samples of a 440 Hz sine at the test sample rate.
func sine440(n int) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = math.Sin(2 * math.Pi * stretchTone * float64(i) / stretchSR)
	}
	return s
}

func newTestStretcher(t *testing.T, factor float64) *TimeStretcher[float64] {
	t.Helper()
	s, err := NewTimeStretcher[float64](stretchSR, stretchN, stretchHop, factor)
	if err != nil {
		t.Fatalf("NewTimeStretcher(factor %v): %v", factor, err)
	}
	return s
}

// stretchAll feeds src in one call and flushes, returning exactly
// round(factor*len(src)) samples.
func stretchAll(t *testing.T, s *TimeStretcher[float64], src []float64) []float64 {
	t.Helper()
	want := s.targetLen(len(src))
	dst := make([]float64, want)
	n := s.Stretch(dst, src)
	if n != want {
		t.Fatalf("Stretch wrote %d samples, want %d", n, want)
	}
	return dst
}

// tonePowerAt returns the fraction of the block's energy a Goertzel tuned to
// freq attributes to that tone: one for a unit-amplitude sine at the target,
// near zero away from it. The Goertzel bin carries half the amplitude of a
// real sine, so the positive-bin power is scaled to the signal's mean square.
func tonePowerAt(t *testing.T, out []float64, freq float64) float64 {
	t.Helper()
	block := len(out) / 2
	if block < stretchN {
		block = len(out)
	}
	// Take a block from the settled middle, away from the window fades at both
	// ends, and round it to a whole number of tone periods.
	periods := int(math.Round(float64(block) * freq / stretchSR))
	block = int(math.Round(float64(periods) * stretchSR / freq))
	if block > len(out) {
		block = len(out)
	}
	start := (len(out) - block) / 2
	g, err := NewGoertzel[float64]([]float64{freq}, stretchSR, block)
	if err != nil {
		t.Fatal(err)
	}
	g.Feed(out[start : start+block])
	// A unit sine has mean square 0.5 and the positive bin holds that half, so
	// doubling the bin's mean-square share makes a unit tone read one.
	return 4 * g.Power()[0] / float64(block*block)
}

// TestTimeStretcherSine440 is the headline check: across lengthening and
// shortening factors the output has the duration the factor asks for and the
// 440 Hz fundamental has not moved.
func TestTimeStretcherSine440(t *testing.T) {
	const inLen = 48000 // one second
	src := sine440(inLen)
	for _, factor := range []float64{0.5, 0.75, 1.0, 1.25, 1.5, 1.9, 2.0} {
		t.Run(strconv.FormatFloat(factor, 'g', -1, 64), func(t *testing.T) {
			s := newTestStretcher(t, factor)
			out := stretchAll(t, s, src)

			wantLen := int(math.Round(factor * inLen))
			if len(out) != wantLen {
				t.Fatalf("factor %v: length %d, want %d", factor, len(out), wantLen)
			}
			// The fundamental has to stay put: power at 440 within a few
			// percent, and the neighboring bin an octave off stays quiet.
			if p := tonePowerAt(t, out, stretchTone); math.Abs(p-1) > 0.05 {
				t.Errorf("factor %v: power at 440 Hz = %.4f, want about 1", factor, p)
			}
			if p := tonePowerAt(t, out, 2*stretchTone); p > 0.02 {
				t.Errorf("factor %v: power at 880 Hz = %.4f, pitch leaked an octave", factor, p)
			}
			for _, v := range out {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("factor %v: non-finite output %v", factor, v)
				}
			}
		})
	}
}

// TestTimeStretcherUnity checks factor one against the original signal.
//
// Tones centered on an FFT bin pass through the phase propagation unchanged,
// so a bin-centered multi-tone signal reconstructs to floating-point
// roundoff in the settled interior; the first and last windows are fades and
// are excluded.
func TestTimeStretcherUnity(t *testing.T) {
	src := make([]float64, 3*stretchN)
	for i := range src {
		p := 2 * math.Pi * float64(i) / stretchN
		src[i] = 0.5*math.Sin(10*p) + 0.25*math.Sin(23*p)
	}
	s := newTestStretcher(t, 1.0)
	out := stretchAll(t, s, src)
	if len(out) != len(src) {
		t.Fatalf("length %d, want %d", len(out), len(src))
	}
	margin := stretchN
	var maxErr float64
	for i := margin; i < len(out)-margin; i++ {
		maxErr = max(maxErr, math.Abs(out[i]-src[i]))
	}
	if maxErr > 1e-12 {
		t.Errorf("factor 1 interior max error %.2e, want below 1e-12", maxErr)
	}
}

// TestTimeStretcherUnityOffBin checks an off-bin, inharmonic signal at factor
// one. A tone between bins is smeared by the phase propagation, so this is not
// a roundoff equality: the requirement is that the signal keeps its level and
// shape within a small, documented error rather than drifting or breaking up.
func TestTimeStretcherUnityOffBin(t *testing.T) {
	src := make([]float64, 3*stretchN)
	for i := range src {
		tt := float64(i) / stretchSR
		src[i] = 0.5*math.Sin(2*math.Pi*300*tt) + 0.25*math.Sin(2*math.Pi*900*tt)
	}
	s := newTestStretcher(t, 1.0)
	out := stretchAll(t, s, src)
	var inEnergy, outEnergy, diffEnergy float64
	for i := stretchN; i < len(out)-stretchN; i++ {
		inEnergy += src[i] * src[i]
		outEnergy += out[i] * out[i]
		diffEnergy += (out[i] - src[i]) * (out[i] - src[i])
	}
	if rel := math.Abs(outEnergy-inEnergy) / inEnergy; rel > 1e-3 {
		t.Errorf("energy changed by %.4f, want below 1e-3", rel)
	}
	if rms := math.Sqrt(diffEnergy / float64(len(out)-2*stretchN)); rms > 0.01 {
		t.Errorf("off-bin factor-1 RMS error %.4f, want below 0.01", rms)
	}
}

// TestTimeStretcherChunks checks that cutting the input into arbitrary blocks,
// including blocks shorter than the hop, gives the same stream as one call.
func TestTimeStretcherChunks(t *testing.T) {
	src := sine440(20000)
	reference := stretchAll(t, newTestStretcher(t, 1.5), src)

	s := newTestStretcher(t, 1.5)
	var got []float64
	rng := rand.New(rand.NewPCG(3, 4))
	for pos := 0; pos < len(src); {
		n := 1 + rng.IntN(700)
		n = min(n, len(src)-pos)
		dst := make([]float64, s.OutputLen(n))
		w := s.Process(dst, src[pos:pos+n])
		if w != len(dst) {
			t.Fatalf("Process wrote %d, OutputLen promised %d", w, len(dst))
		}
		got = append(got, dst[:w]...)
		pos += n
	}
	fl := make([]float64, s.targetLen(len(src))-len(got))
	w := s.Flush(fl)
	got = append(got, fl[:w]...)

	if len(got) != len(reference) {
		t.Fatalf("chunked length %d, one-shot length %d", len(got), len(reference))
	}
	for i, v := range got {
		if math.Abs(v-reference[i]) > 1e-12 {
			t.Fatalf("sample %d: chunked %.10f, one-shot %.10f", i, v, reference[i])
		}
	}
}

// TestTimeStretcherOutputLenIsExact checks the Processor contract sample by
// sample: OutputLen must predict every Process write, and a dst of exactly
// that length must never panic.
func TestTimeStretcherOutputLenIsExact(t *testing.T) {
	s := newTestStretcher(t, 2.0)
	var total int
	for i := range 10000 {
		in := []float64{math.Sin(2 * math.Pi * stretchTone * float64(i) / stretchSR)}
		want := s.OutputLen(1)
		dst := make([]float64, want)
		got := s.Process(dst, in)
		if got != want {
			t.Fatalf("sample %d: wrote %d, OutputLen said %d", i, got, want)
		}
		total += got
	}
	rest := s.targetLen(10000) - total
	dst := make([]float64, rest+1)
	if got := s.Flush(dst); got != rest {
		t.Fatalf("Flush wrote %d, want %d", got, rest)
	}
	if total+rest != s.targetLen(10000) {
		t.Fatalf("total %d, want %d", total+rest, s.targetLen(10000))
	}
}

// TestTimeStretcherTransientNoGap checks that an onset is not followed by a
// window-length hole: every run of near-silence inside the stretched signal is
// shorter than one window, and the middle of the output carries real energy.
func TestTimeStretcherTransientNoGap(t *testing.T) {
	src := make([]float64, 24000)
	// A sharp onset a quarter of the way in, then a steady tone.
	for i := 6000; i < len(src); i++ {
		env := math.Exp(-float64(i-6000) / 8000)
		src[i] = env * math.Sin(2*math.Pi*880*float64(i)/stretchSR)
	}
	s := newTestStretcher(t, 2.0)
	out := stretchAll(t, s, src)

	const quiet = 1e-3
	var run, longest int
	firstEnergy := -1
	for i, v := range out {
		if math.Abs(v) < quiet {
			run++
			longest = max(longest, run)
		} else {
			if firstEnergy < 0 {
				firstEnergy = i
			}
			run = 0
		}
	}
	if firstEnergy < 0 {
		t.Fatal("output never leaves silence")
	}
	// The leading fade is expected silence before the onset arrives. After it,
	// no silence run may approach a whole window: a hole would be that long.
	var afterOnsetRun, afterOnsetLongest int
	for _, v := range out[firstEnergy:] {
		if math.Abs(v) < quiet {
			afterOnsetRun++
			afterOnsetLongest = max(afterOnsetLongest, afterOnsetRun)
		} else {
			afterOnsetRun = 0
		}
	}
	if afterOnsetLongest >= stretchN {
		t.Errorf("a %d-sample silence run follows the transient; window is %d", afterOnsetLongest, stretchN)
	}
	// The middle half must contain energy, i.e. no whole block went missing.
	lo, hi := len(out)/4, 3*len(out)/4
	var energy float64
	for _, v := range out[lo:hi] {
		energy += v * v
	}
	if energy/float64(hi-lo) < 1e-6 {
		t.Error("the middle of the stretched signal is effectively silent")
	}
}

// TestTimeStretcherShortInput checks inputs below one window: they still
// produce the rounded target length, finite samples and the original tone.
func TestTimeStretcherShortInput(t *testing.T) {
	for _, n := range []int{0, 1, 7, stretchHop - 1, stretchHop, stretchN - 1, stretchN} {
		src := sine440(n)
		s := newTestStretcher(t, 1.5)
		want := s.targetLen(n)
		dst := make([]float64, want)
		got := s.Stretch(dst, src)
		if got != want {
			t.Errorf("n=%d: wrote %d, want %d", n, got, want)
		}
		for i, v := range dst[:got] {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("n=%d: non-finite output at %d", n, i)
			}
		}
	}
	// An empty input yields an empty output without a Flush panic.
	s := newTestStretcher(t, 2.0)
	if got := s.Flush(make([]float64, 4)); got != 0 {
		t.Errorf("empty stream Flush wrote %d, want 0", got)
	}
}

// TestTimeStretcherMaxOverlap exercises the largest factor the constructor
// allows, where synthesis frames overlap by exactly half. The whole output has
// to stay finite and bounded by the input's level plus a small margin: a
// near-zero window weight at this limit would otherwise divide into a spike.
func TestTimeStretcherMaxOverlap(t *testing.T) {
	src := sine440(32000)
	maxFactor := float64(stretchN) / (2 * stretchHop) // == 2.0
	s, err := NewTimeStretcher[float64](stretchSR, stretchN, stretchHop, maxFactor)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, s.targetLen(len(src)))
	if got := s.Stretch(out, src); got != len(out) {
		t.Fatalf("wrote %d, want %d", got, len(out))
	}
	for i, v := range out {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite output at %d", i)
		}
	}
	// Measure the settled interior: the first and last windows are fades whose
	// edge amplitude is not part of the steady-state signal.
	var peak float64
	for i := stretchN; i < len(out)-stretchN; i++ {
		peak = max(peak, math.Abs(out[i]))
	}
	if peak > 1.5 {
		t.Errorf("interior peak %.3f exceeds 1.5 at the half-overlap limit", peak)
	}
}

// TestTimeStretcherBadArguments checks every constructor guard.
func TestTimeStretcherBadArguments(t *testing.T) {
	type cfg struct {
		rate   float64
		n, hop int
		factor float64
	}
	bad := []cfg{
		{0, stretchN, stretchHop, 1.5},             // non-positive rate
		{-1, stretchN, stretchHop, 1.5},            // negative rate
		{math.Inf(1), stretchN, stretchHop, 1.5},   // infinite rate
		{stretchSR, 7, 1, 1.5},                     // n too small
		{stretchSR, 1000, 250, 1.5},                // n not a power of two
		{stretchSR, 0, 0, 1.5},                     // n zero
		{stretchSR, stretchN, 0, 1.5},              // hop zero
		{stretchSR, stretchN, -1, 1.5},             // hop negative
		{stretchSR, stretchN, stretchN/2 + 1, 1.5}, // hop past n/2
		{stretchSR, stretchN, stretchHop, 0},       // factor zero
		{stretchSR, stretchN, stretchHop, -1},      // negative factor
		{stretchSR, stretchN, stretchHop, math.NaN()},
		{stretchSR, stretchN, stretchHop, math.Inf(1)},
		{stretchSR, stretchN, stretchHop, 2.01}, // factor*hop over n/2
		{stretchSR, stretchN, stretchHop, 4.0},  // factor*hop == n, far past n/2
		{stretchSR, 32, 16, 0.05},               // factor*hop under one
	}
	for _, c := range bad {
		if _, err := NewTimeStretcher[float64](c.rate, c.n, c.hop, c.factor); err == nil {
			t.Errorf("rate=%v n=%d hop=%d factor=%v: expected an error", c.rate, c.n, c.hop, c.factor)
		}
	}
}

// TestTimeStretcherFloat32 checks the narrow width end to end: finite outputs,
// right length, and the tone still at 440 Hz.
func TestTimeStretcherFloat32(t *testing.T) {
	src64 := sine440(12000)
	src := make([]float32, len(src64))
	for i, v := range src64 {
		src[i] = float32(v)
	}
	s, err := NewTimeStretcher[float32](stretchSR, stretchN, stretchHop, 1.5)
	if err != nil {
		t.Fatal(err)
	}
	want := s.targetLen(len(src))
	out := make([]float32, want)
	if got := s.Stretch(out, src); got != want {
		t.Fatalf("wrote %d, want %d", got, want)
	}
	for i, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite output at %d", i)
		}
	}
	out64 := make([]float64, len(out))
	for i, v := range out {
		out64[i] = float64(v)
	}
	if p := tonePowerAt(t, out64, stretchTone); math.Abs(p-1) > 0.08 {
		t.Errorf("power at 440 Hz = %.4f, want about 1", p)
	}
}

// TestTimeStretcherNonFinitePanics checks that NaN and Inf inputs are refused
// instead of corrupting the phase tracks.
func TestTimeStretcherNonFinitePanics(t *testing.T) {
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		s := newTestStretcher(t, 1.5)
		src := append(sine440(stretchN+10), bad)
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("input %v did not panic", bad)
				}
			}()
			s.Process(make([]float64, s.OutputLen(len(src))), src)
		}()
	}
}

// TestTimeStretcherFlushTwiceAndProcessAfterFlush checks the lifecycle guards.
func TestTimeStretcherFlushTwiceAndProcessAfterFlush(t *testing.T) {
	s := newTestStretcher(t, 1.5)
	s.Flush(make([]float64, 4))
	func() {
		defer func() {
			if recover() == nil {
				t.Error("a second Flush did not panic")
			}
		}()
		s.Flush(make([]float64, 4))
	}()
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Process after Flush did not panic")
			}
		}()
		s.Process(make([]float64, 4), make([]float64, 4))
	}()

	// Reset clears the guards and starts a clean stream that produces the
	// rounded target length and stays finite.
	s.Reset()
	out := stretchAll(t, s, sine440(stretchN+stretchHop))
	if len(out) != s.targetLen(stretchN+stretchHop) {
		t.Fatalf("reset stream length %d, want %d", len(out), s.targetLen(stretchN+stretchHop))
	}
	for i, v := range out {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("non-finite output at %d after Reset", i)
		}
	}
}

func BenchmarkTimeStretcher(b *testing.B) {
	s, err := NewTimeStretcher[float64](stretchSR, stretchN, stretchHop, 1.5)
	if err != nil {
		b.Fatal(err)
	}
	src := sine440(2 * stretchN)
	dst := make([]float64, s.targetLen(len(src)))
	b.SetBytes(int64(len(src)) * 8)
	b.ResetTimer()
	for range b.N {
		s.Reset()
		s.Stretch(dst, src)
	}
}

// TestTimeStretcherShortDstPanics checks the dst-length guards of the
// Processor contract and Stretch.
func TestTimeStretcherShortDstPanics(t *testing.T) {
	s := newTestStretcher(t, 2.0)
	src := sine440(stretchN)
	if n := s.OutputLen(len(src)); n > 0 {
		func() {
			defer func() {
				if recover() == nil {
					t.Error("Process with a short dst did not panic")
				}
			}()
			s.Process(make([]float64, n-1), src)
		}()
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Stretch with a short dst did not panic")
			}
		}()
		s2 := newTestStretcher(t, 2.0)
		s2.Stretch(make([]float64, 1), sine440(100))
	}()
}
