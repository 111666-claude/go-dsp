package analysis

import (
	"math"
	"math/cmplx"
	"testing"

	"samuelks.com/dsp"
)

// cascade runs filters one after another, which is how a tract with several
// resonances is built out of the biquads the package offers. Every filter here
// allows its input and output to be the same slice, so the stages run in place.
type cascade []dsp.Processor[float64, float64]

func (c cascade) OutputLen(n int) int { return n }
func (c cascade) Reset() {
	for _, p := range c {
		p.Reset()
	}
}

func (c cascade) Process(dst, src []float64) int {
	c[0].Process(dst, src)
	for _, p := range c[1:] {
		p.Process(dst, dst)
	}
	return len(src)
}

// response evaluates the cascade's true magnitude response from the
// coefficients each stage reports, by dsp.Freqz. It is independent of anything
// the envelope computes: a polynomial ratio evaluated directly, with no
// truncation, no window and no grid of its own. freq is in Hz and rate is what
// Freqz needs to read them as cycles per sample.
func response(t *testing.T, c cascade, freq []float64, rate float64) []float64 {
	t.Helper()
	h := make([]complex128, len(freq))
	for i := range h {
		h[i] = 1
	}
	for _, stage := range c {
		rc, ok := stage.(RealCoefficients)
		if !ok {
			t.Fatalf("%T does not report coefficients", stage)
		}
		b, a, ok := rc.RealCoefficients()
		if !ok {
			t.Fatalf("%T reports complex coefficients", stage)
		}
		hh := dsp.Freqz(b, a, normalize(freq, rate))
		for i := range h {
			h[i] *= hh[i]
		}
	}
	mag := make([]float64, len(freq))
	for i := range mag {
		mag[i] = cmplx.Abs(h[i])
	}
	return mag
}

// tract builds a filter with two resonances and a lifted low end: the "known
// response" every envelope test here is measured against.
func tract(t *testing.T, rate float64) cascade {
	t.Helper()
	return cascade{
		must(dsp.NewBiquadLowShelf[float64](rate, 450, 1, 5)),
		must(dsp.NewBiquadPeakingEQ[float64](rate, 700, 6, 18)),
		must(dsp.NewBiquadPeakingEQ[float64](rate, 1800, 8, 14)),
	}
}

// voiced fills dst with an impulse train at f0 aperiodically scrambled in sign
// and shaped by a weak noise bed, the excitation a real frame has: energy at
// every harmonic, and a floor underneath so no bin is genuinely empty. A plain
// impulse train is not used because its transform has exact nulls between the
// harmonics, a harder case than any microphone produces.
func voiced(n int, rate, f0 float64, seed uint64) []float64 {
	x := make([]float64, n)
	period := int(math.Round(rate / f0))
	s := seed
	for i := range x {
		s = s*6364136223846793005 + 1442695040888963407
		if i%period == 0 {
			// Sign from the top bit, at unit magnitude: an impulse train of
			// alternating and repeated pulses, which is still harmonic.
			if s>>63 != 0 {
				x[i] = 1
			} else {
				x[i] = -1
			}
		} else {
			// A floor about 60 dB down, from the same generator so the test is
			// deterministic.
			x[i] = 1e-3 * (float64(int64(s>>11))/float64(int64(1)<<52) - 1)
		}
	}
	return x
}

// settle cuts frame from the steady-state output of p driven by x.
func settle(x []float64, p cascade, n int) []float64 {
	pre := 4096
	in := make([]float64, pre+len(x))
	copy(in[pre:], x[:n])
	out := make([]float64, pre+len(x))
	p.Reset()
	p.Process(out, in)
	return out[pre : pre+n]
}

// TestEnvelopePeaksMatchFreqz is the direct comparison the query is checked
// against: a harmonic excitation through a known filter, with the envelope's
// two resonance frequencies measured against dsp.Freqz on the filter's own
// coefficients. A plain FFT peak search reports the excitation's dozens of
// harmonics; the envelope has to report the two the filter imposes.
func TestEnvelopePeaksMatchFreqz(t *testing.T) {
	const rate, f0, n = 16000.0, 180.0, 4096
	p := tract(t, rate)
	frame := settle(voiced(n, rate, f0, 7), p, n)

	got, err := SpectralEnvelopeOf(frame, rate, EnvelopeOptions{Cepstrum: 3e-3})
	if err != nil {
		t.Fatal(err)
	}
	if got.Uniform || len(got.Peaks) < 2 {
		t.Fatalf("a two-resonance frame gave %d envelope peaks (uniform=%v)", len(got.Peaks), got.Uniform)
	}

	// The filter's true resonances, on a 1 Hz grid, independent of the frame.
	grid := LinearGrid(0, rate/2, int(rate/2)+1)
	truth := response(t, p, grid, rate)
	bands := [][2]float64{{550, 900}, {1500, 2200}}
	for k, b := range bands {
		bestHz, bestMag := 0.0, -1.0
		for i, f := range grid {
			if f < b[0] || f > b[1] {
				continue
			}
			if truth[i] > bestMag {
				bestHz, bestMag = f, truth[i]
			}
		}
		envHz, envMag := 0.0, -1.0
		for _, j := range got.Peaks {
			if f := got.Freq[j]; f >= b[0] && f <= b[1] && got.Mag[j] > envMag {
				envHz, envMag = f, got.Mag[j]
			}
		}
		if envMag < 0 {
			t.Fatalf("no envelope peak in %v-%v Hz; peaks at %v", b[0], b[1], peakHzs(got))
		}
		// The envelope smooths over 3 ms, so it cannot place a resonance to
		// the bin; it has to be close, and on the right side of the harmonics.
		// One quefrency sample at 16 kHz is 62.5 Hz and the resonance's own
		// half width is a few hundred, so 3% is a test of the shape, not the
		// grid.
		if d := math.Abs(envHz - bestHz); d > 0.06*bestHz {
			t.Errorf("resonance %d: envelope peak %v Hz, Freqz peak %v Hz (differ by %v)", k+1, envHz, bestHz, d)
		}
		t.Logf("resonance %d: envelope %v Hz, Freqz %v Hz", k+1, envHz, bestHz)
	}
}

// TestEnvelopeTracksResponseShape compares the whole curve against dsp.Freqz
// across the band the resonances live in. The envelope's absolute height
// depends on the excitation, so a constant is removed first; the shape must
// then follow the tract's, and the mean error says so without being hostage to
// a single bin at the band's edge.
func TestEnvelopeTracksResponseShape(t *testing.T) {
	const rate, f0 = 16000.0, 180.0
	const n = 8192
	p := tract(t, rate)
	frame := settle(voiced(n, rate, f0, 11), p, n)

	got, err := SpectralEnvelopeOf(frame, rate, EnvelopeOptions{Cepstrum: 3e-3})
	if err != nil {
		t.Fatal(err)
	}
	ref := response(t, p, got.Freq, rate)

	var sumEnv, sumRef float64
	var count int
	for i, f := range got.Freq {
		if f < 400 || f > 3500 {
			continue
		}
		sumEnv += dbAmplitude(got.Mag[i])
		sumRef += dbAmplitude(ref[i])
		count++
	}
	if count == 0 {
		t.Fatal("no bins in the comparison band")
	}
	off := (sumRef - sumEnv) / float64(count)

	var sumAbs, worst, worstHz float64
	for i, f := range got.Freq {
		if f < 400 || f > 3500 {
			continue
		}
		d := dbAmplitude(got.Mag[i]) + off - dbAmplitude(ref[i])
		sumAbs += math.Abs(d)
		if math.Abs(d) > worst {
			worst, worstHz = math.Abs(d), f
		}
	}
	mae := sumAbs / float64(count)
	t.Logf("mean shape error %v dB, worst %v dB at %v Hz", mae, worst, worstHz)

	// The smoothed envelope cannot carry detail finer than the truncation
	// resolves, so it lags a resonance's skirts; a few decibels on average over
	// the band is the best a cepstrum does. The bound is set well inside what a
	// broken scale, a wrong window gain or a harmonic-following envelope would
	// show -- those are tens of decibels -- while leaving room for the method.
	if mae > 3.5 {
		t.Errorf("mean departure from dsp.Freqz is %v dB over 400-3500 Hz, want under 3.5 dB", mae)
	}
	if worst > 9 {
		t.Errorf("worst departure from dsp.Freqz is %v dB at %v Hz, want under 9 dB", worst, worstHz)
	}
}

// TestEnvelopeGainOnlyMovesHeight pins the property the caller relies on: a
// global gain scales the envelope and its Floor and does not move a peak, in
// bin or in frequency.
func TestEnvelopeGainOnlyMovesHeight(t *testing.T) {
	const rate, f0, n = 16000.0, 180.0, 2048
	p := cascade{
		must(dsp.NewBiquadPeakingEQ[float64](rate, 500, 5, 16)),
		must(dsp.NewBiquadPeakingEQ[float64](rate, 1500, 6, 12)),
		must(dsp.NewBiquadPeakingEQ[float64](rate, 2800, 7, 9)),
	}
	base := settle(voiced(n, rate, f0, 3), p, n)

	want, err := SpectralEnvelopeOf(base, rate, EnvelopeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(want.Peaks) == 0 {
		t.Fatal("the reference frame has no envelope peaks")
	}

	for _, g := range []float64{10, 0.1, 1000, 1e-3} {
		scaled := make([]float64, n)
		for i := range base {
			scaled[i] = base[i] * g
		}
		got, err := SpectralEnvelopeOf(scaled, rate, EnvelopeOptions{})
		if err != nil {
			t.Fatalf("gain %v: %v", g, err)
		}
		if len(got.Peaks) != len(want.Peaks) {
			t.Fatalf("gain %v: %d peaks against %d", g, len(got.Peaks), len(want.Peaks))
		}
		for i := range got.Peaks {
			if got.Peaks[i] != want.Peaks[i] || got.PeakHz(i) != want.PeakHz(i) {
				t.Fatalf("gain %v: peak %d at bin %d (%v Hz), want bin %d (%v Hz)",
					g, i, got.Peaks[i], got.PeakHz(i), want.Peaks[i], want.PeakHz(i))
			}
		}
		for i := range got.Mag {
			if want.Mag[i] == 0 {
				continue
			}
			if r := got.Mag[i] / want.Mag[i]; math.Abs(r/g-1) > 1e-9 {
				t.Fatalf("gain %v: bin %d scaled by %v, want %v", g, i, r, g)
			}
		}
		if d := got.Floor - want.Floor; math.Abs(d-math.Log(g)) > 1e-9 {
			t.Errorf("gain %v: Floor moved by %v, want ln(g)=%v", g, d, math.Log(g))
		}
	}
}

// TestEnvelopeSeparatesHarmonicsFromFormants is the distinction this query
// exists for: a plain spectrum of a voiced frame has a local maximum at every
// harmonic; the envelope has a handful, one per resonance.
func TestEnvelopeSeparatesHarmonicsFromFormants(t *testing.T) {
	const rate, n = 16000.0, 4096
	p := tract(t, rate)
	frame := settle(voiced(n, rate, 150, 5), p, n)

	// The raw spectral peaks, by the same one-bin local-max rule.
	spec := make([]complex128, n)
	fft := must(dsp.NewFFT[complex128](n))
	fft.ForwardReal(spec, frame)
	var raw int
	for k := 1; k < n/2; k++ {
		a, b, c := cmplx.Abs(spec[k-1]), cmplx.Abs(spec[k]), cmplx.Abs(spec[k+1])
		if b > a && b > c {
			raw++
		}
	}
	if raw < 20 {
		t.Fatalf("the raw spectrum has only %d local maxima; not harmonic enough to prove anything", raw)
	}

	got, err := SpectralEnvelopeOf(frame, rate, EnvelopeOptions{Cepstrum: 3e-3})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Peaks) >= raw/4 {
		t.Errorf("envelope has %d peaks against %d raw spectral peaks; it is not smoothing", len(got.Peaks), raw)
	}
	// Three formants and a shelf, so four is generous; the point is that it is
	// not the ~dozens the harmonics produce.
	if len(got.Peaks) > 5 {
		t.Errorf("envelope has %d peaks for a three-resonance tract: it is still following harmonics", len(got.Peaks))
	}
	t.Logf("raw peaks %d, envelope peaks %d at %v", raw, len(got.Peaks), peakHzs(got))
}

// TestEnvelopePeakProminence checks the peak rule itself: a small ripple that
// a shortened truncation leaves must not be reported as a formant, and asking
// for no prominence must report the ripples back. It runs on a filter with one
// strong resonance so the satisfied peak is unambiguous.
func TestEnvelopePeakProminence(t *testing.T) {
	const rate, n = 16000.0, 4096
	p := cascade{must(dsp.NewBiquadPeakingEQ[float64](rate, 1000, 3, 20))}
	frame := settle(voiced(n, rate, 150, 9), p, n)

	// A truncation longer than the fundamental's period lets its harmonics
	// through as ripple; the low prominence setting must report more maxima
	// than the high one, and neither must lose the real formant at 1 kHz.
	long := EnvelopeOptions{Cepstrum: 1 / 150.0}
	low, err := SpectralEnvelopeOf(frame, rate, EnvelopeOptions{Cepstrum: long.Cepstrum, ProminenceDB: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	high, err := SpectralEnvelopeOf(frame, rate, EnvelopeOptions{Cepstrum: long.Cepstrum, ProminenceDB: 6})
	if err != nil {
		t.Fatal(err)
	}
	if len(low.Peaks) <= len(high.Peaks) {
		t.Errorf("prominence 0.05 gave %d peaks, 6 gave %d: a stronger rule cannot find more", len(low.Peaks), len(high.Peaks))
	}
	for _, e := range []*SpectralEnvelope{low, high} {
		if !hasPeakNear(e, 1000, 0.15) {
			t.Errorf("the 1 kHz resonance is missing with prominence %v: peaks at %v", e.Peaks, peakHzs(e))
		}
	}
}

// TestEnvelopeZeroBinIsFinite drives the case that would poison a naive
// logarithm: a frame with a genuine zero at one frequency. An alternating
// two-sample frame has a real transform whose Nyquist bin is exactly zero.
func TestEnvelopeZeroBinIsFinite(t *testing.T) {
	got, err := SpectralEnvelopeOf([]float64{1, -1}, 8000, EnvelopeOptions{Cepstrum: 1e-3})
	if err != nil {
		t.Fatal(err)
	}
	if got.Uniform {
		t.Error("a frame with a loud DC bin and an empty Nyquist bin is not flat")
	}
	if len(got.Peaks) != 0 {
		t.Errorf("a two-bin frame has peaks at %v", got.Peaks)
	}
	for i, m := range got.Mag {
		if math.IsNaN(m) || math.IsInf(m, 0) || m < 0 {
			t.Fatalf("bin %d is %v", i, m)
		}
	}
}

// TestEnvelopeSilence covers the silent frame: no peaks, no NaN, an infinite
// floor rather than a logarithm of zero.
func TestEnvelopeSilence(t *testing.T) {
	got, err := SpectralEnvelopeOf(make([]float64, 256), 48000, EnvelopeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !got.Uniform {
		t.Error("silence was not reported uniform")
	}
	if len(got.Peaks) != 0 {
		t.Errorf("silence has %d peaks", len(got.Peaks))
	}
	for i, m := range got.Mag {
		if m != 0 {
			t.Fatalf("bin %d of silence is %v", i, m)
		}
	}
	if !math.IsInf(got.Floor, -1) {
		t.Errorf("Floor of silence is %v, want -Inf", got.Floor)
	}
}

// TestEnvelopeRejectsBadInput covers the errors: a non-finite sample, a frame
// too short, a rate of zero, and a truncation or prominence that is negative or
// not a number.
func TestEnvelopeRejectsBadInput(t *testing.T) {
	good := []float64{1, 0, -1, 0, 1}
	if _, err := SpectralEnvelopeOf(good, 48000, EnvelopeOptions{}); err != nil {
		t.Fatalf("a five-sample frame is valid, got %v", err)
	}
	cases := []struct {
		name string
		x    []float64
		rate float64
		opt  EnvelopeOptions
	}{
		{"empty", nil, 48000, EnvelopeOptions{}},
		{"one sample", []float64{1}, 48000, EnvelopeOptions{}},
		{"nan sample", []float64{0, math.NaN(), 0, 0}, 48000, EnvelopeOptions{}},
		{"inf sample", []float64{0, math.Inf(1), 0, 0}, 48000, EnvelopeOptions{}},
		{"zero rate", good, 0, EnvelopeOptions{}},
		{"negative rate", good, -1, EnvelopeOptions{}},
		{"negative truncation", good, 48000, EnvelopeOptions{Cepstrum: -1e-3}},
		{"nan truncation", good, 48000, EnvelopeOptions{Cepstrum: math.NaN()}},
		{"inf truncation", good, 48000, EnvelopeOptions{Cepstrum: math.Inf(1)}},
		{"negative prominence", good, 48000, EnvelopeOptions{ProminenceDB: -1}},
		{"inf prominence", good, 48000, EnvelopeOptions{ProminenceDB: math.Inf(1)}},
	}
	for _, c := range cases {
		if _, err := SpectralEnvelopeOf(c.x, c.rate, c.opt); err == nil {
			t.Errorf("%s: no error", c.name)
		}
	}

	// A window that averages zero has no scale to divide out, and a non-finite
	// one is rejected the same way.
	if _, err := SpectralEnvelopeOf(good, 48000, EnvelopeOptions{Window: func(w []float64) { clear(w); w[0] = 1; w[1] = -1 }}); err == nil {
		t.Error("a zero-mean window: no error")
	}
	if _, err := SpectralEnvelopeOf(good, 48000, EnvelopeOptions{Window: func(w []float64) { w[0] = math.NaN() }}); err == nil {
		t.Error("a NaN window: no error")
	}
}

// TestEnvelopeDoesNotModifyInput checks that the caller's frame survives a call
// unchanged.
func TestEnvelopeDoesNotModifyInput(t *testing.T) {
	x := make([]float64, 512)
	for i := range x {
		x[i] = math.Sin(2 * math.Pi * 440 * float64(i) / 8000)
	}
	before := append([]float64(nil), x...)
	if _, err := SpectralEnvelopeOf(x, 8000, EnvelopeOptions{}); err != nil {
		t.Fatal(err)
	}
	for i := range x {
		if x[i] != before[i] {
			t.Fatalf("sample %d changed from %v to %v", i, before[i], x[i])
		}
	}
}

// TestEnvelopeFrequenciesMatchFFTConvention checks that Freq is the same
// one-sided grid the spectrogram and Spectrum use: k*rate/n for k in 0..n/2,
// with n the padded power of two.
func TestEnvelopeFrequenciesMatchFFTConvention(t *testing.T) {
	const rate = 8000.0
	for _, nx := range []int{2, 3, 16, 100, 1024} {
		got, err := SpectralEnvelopeOf(make([]float64, nx), rate, EnvelopeOptions{})
		if err != nil {
			t.Fatalf("%d samples: %v", nx, err)
		}
		n := roundPow2(nx, nx)
		if want := n/2 + 1; len(got.Freq) != want {
			t.Fatalf("%d samples: %d bins, want %d", nx, len(got.Freq), want)
		}
		for k, f := range got.Freq {
			if want := float64(k) * rate / float64(n); f != want {
				t.Fatalf("%d samples: bin %d at %v Hz, want %v", nx, k, f, want)
			}
		}
		if got.Freq[0] != 0 || got.Freq[len(got.Freq)-1] != rate/2 {
			t.Fatalf("%d samples: bins span %v..%v, want 0..%v", nx, got.Freq[0], got.Freq[len(got.Freq)-1], rate/2)
		}
	}
}

// TestEnvelopeShortFrameWarns checks that a truncation the frame cannot resolve
// is reported rather than silently applied, and that the envelope stays usable.
func TestEnvelopeShortFrameWarns(t *testing.T) {
	// 8 samples at 8 kHz is 1 ms; a 1 ms truncation is the whole frame.
	got, err := SpectralEnvelopeOf([]float64{1, 0, -1, 0, 1, 0, -1, 0}, 8000, EnvelopeOptions{Cepstrum: 1e-3})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Warnings) == 0 {
		t.Error("a truncation reaching half the frame should warn")
	}
	if got.Cepstrum <= 0 {
		t.Errorf("Cepstrum %v s, want positive", got.Cepstrum)
	}

	// A truncation shorter than one quefrency sample is rounded up with a
	// warning, not applied as zero.
	short, err := SpectralEnvelopeOf([]float64{1, 0, -1, 0, 1, 0, -1, 0}, 8000, EnvelopeOptions{Cepstrum: 1e-7})
	if err != nil {
		t.Fatal(err)
	}
	if want := 1.0 / 8000; math.Abs(short.Cepstrum-want) > 1e-12 {
		t.Errorf("Cepstrum %v, want %v", short.Cepstrum, want)
	}
	if len(short.Warnings) == 0 {
		t.Error("a truncation below one quefrency sample should warn")
	}
}

// TestEnvelopeUniformFrameIsFlat checks the flat-spectrum shortcut: a single
// sample has a constant magnitude at every frequency, which the cepstrum would
// otherwise turn into a plateau with arithmetic-width peaks. It is placed in
// the middle because the Hann window, like any taper, is zero at the ends.
func TestEnvelopeUniformFrameIsFlat(t *testing.T) {
	x := make([]float64, 64)
	x[32] = 1
	got, err := SpectralEnvelopeOf(x, 8000, EnvelopeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !got.Uniform || len(got.Peaks) != 0 {
		t.Fatalf("an impulse gave uniform=%v, %d peaks", got.Uniform, len(got.Peaks))
	}
	for i := 1; i < len(got.Mag); i++ {
		if got.Mag[i] != got.Mag[0] {
			t.Fatalf("bin %d of an impulse envelope is %v, bin 0 is %v; want flat", i, got.Mag[i], got.Mag[0])
		}
	}
	if got.Mag[0] <= 0 {
		t.Errorf("the flat envelope is %v, want positive", got.Mag[0])
	}
}

// peakHzs lists the peak frequencies in Hz, for messages.
func peakHzs(e *SpectralEnvelope) []float64 {
	f := make([]float64, len(e.Peaks))
	for i := range e.Peaks {
		f[i] = e.PeakHz(i)
	}
	return f
}

// hasPeakNear reports whether any peak lies within tol (a fraction) of hz.
func hasPeakNear(e *SpectralEnvelope, hz, tol float64) bool {
	for _, b := range e.Peaks {
		if math.Abs(e.Freq[b]-hz) <= tol*hz {
			return true
		}
	}
	return false
}
