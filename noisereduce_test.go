package dsp

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

// toneHz builds n samples of a sine at hz and amplitude amp at rate Hz.
func toneHz(n int, rate, hz, amp float64) []float64 {
	s := make([]float64, n)
	w := 2 * math.Pi * hz / rate
	for i := range s {
		s[i] = amp * math.Sin(w*float64(i))
	}
	return s
}

// dualTone builds the fixed two-frequency test signal used across the
// denoiser tests: fCut is the band the noise clip contains and fKeep is the
// band that must survive. Both frequencies are exact bin centers of n at
// rate so a rectangular/windowed bin measurement is coherent.
func dualTone(n int, rate, fCut, fKeep, amp float64) []float64 {
	a := toneHz(n, rate, fCut, amp)
	b := toneHz(n, rate, fKeep, amp)
	for i := range a {
		a[i] += b[i]
	}
	return a
}

// binAmplitude measures the amplitude of bin k of the n-sample segment
// x[start:start+n] using the denoiser's default Kaiser window. For a tone
// exactly on bin k the 2*|X[k]|/sum(window) estimate recovers its amplitude.
func binAmplitude(t *testing.T, x []float64, start, n, k int) float64 {
	t.Helper()
	if start < 0 || start+n > len(x) {
		t.Fatalf("binAmplitude: segment [%d,%d) outside %d samples", start, start+n, len(x))
	}
	w := make([]float64, n)
	KaiserWindow(w, noiseDefaultBeta)
	frame := make([]float64, n)
	var sumW float64
	for i := range n {
		frame[i] = x[start+i] * w[i]
		sumW += w[i]
	}
	f, err := NewFFT[complex128](n)
	if err != nil {
		t.Fatal(err)
	}
	spec := make([]complex128, n)
	f.ForwardReal(spec, frame)
	return 2 * cmplx.Abs(spec[k]) / sumW
}

// runDenoiseBlocked feeds x to a fresh SpectralDenoiser in blocks of block
// samples and collects every output, including Flush. The concatenated
// result must have exactly len(x) samples.
func runDenoiseBlocked[T Float](t *testing.T, p *NoiseProfile, gain NoiseGainConfig, x []T, block int) []T {
	t.Helper()
	if block <= 0 {
		t.Fatalf("block size must be positive, got %d", block)
	}
	d, err := NewSpectralDenoiser[T](p, gain)
	if err != nil {
		t.Fatal(err)
	}
	var got []T
	for off := 0; off < len(x); off += block {
		src := x[off:min(off+block, len(x))]
		dst := make([]T, d.OutputLen(len(src)))
		n := d.Process(dst, src)
		got = append(got, dst[:n]...)
	}
	tail := make([]T, d.FlushLen())
	n := d.Flush(tail)
	if n != len(tail) {
		t.Fatalf("Flush wrote %d samples, sized %d", n, len(tail))
	}
	got = append(got, tail...)
	if len(got) != len(x) {
		t.Fatalf("block %d: collected %d samples, want %d", block, len(got), len(x))
	}
	return got
}

func assertFloat64Close(t *testing.T, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length %d vs want %d", len(got), len(want))
	}
	var maxDiff float64
	at := -1
	for i := range got {
		if d := math.Abs(got[i] - want[i]); d > maxDiff {
			maxDiff, at = d, i
		}
	}
	if maxDiff > tol {
		t.Errorf("outputs differ by max %.3g at index %d (got %.6g want %.6g)", maxDiff, at, got[at], want[at])
	}
}

// TestSpectralDenoiseDualToneBandSelection is the headline scenario: a fixed
// two-frequency signal plus an independent noise clip containing only the
// lower frequency. The learned band must be strongly suppressed while the
// other frequency is preserved, and the profile must localize its floor.
func TestSpectralDenoiseDualToneBandSelection(t *testing.T) {
	const rate = 16000.0
	const n = 1024
	const kCut, kKeep = 64, 160 // 1000 Hz and 2500 Hz at 16 kHz / 1024
	const fCut = float64(kCut) * rate / n
	const fKeep = float64(kKeep) * rate / n
	const amp = 0.5

	cfg := NoiseReduceConfig{FrameSize: n}

	// The independent noise sample contains only the cut frequency.
	noise := toneHz(2*int(rate), rate, fCut, amp)
	x := dualTone(int(1.5*rate), rate, fCut, fKeep, amp)

	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.FrameSize != n || p.Hop != n/2 {
		t.Fatalf("profile geometry %d/%d, want %d/%d", p.FrameSize, p.Hop, n, n/2)
	}
	if p.Frames < 10 {
		t.Errorf("profile averaged only %d frames", p.Frames)
	}
	if len(p.NoisePower) != n/2+1 {
		t.Fatalf("noise bins = %d, want %d", len(p.NoisePower), n/2+1)
	}
	// The floor lives at the cut bin; the distant keep bin sees only window
	// leakage from the cut tone.
	if p.NoisePower[kCut] <= 1e4*p.NoisePower[kKeep] {
		t.Errorf("noise floor not localized: bin %d power %g, bin %d power %g (ratio %g)",
			kCut, p.NoisePower[kCut], kKeep, p.NoisePower[kKeep], p.NoisePower[kCut]/p.NoisePower[kKeep])
	}

	gain := DefaultNoiseGainConfig()
	out, err := DenoiseProfile[float64](x, p, gain)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(x) {
		t.Fatalf("output length %d, want %d (duration must be kept)", len(out), len(x))
	}
	for i, v := range out {
		if !finiteFloat(v) {
			t.Fatalf("non-finite output at index %d", i)
		}
	}

	// Measure a settled middle frame, well past the stream edges and any
	// gain-smoothing start.
	const start = 4096
	aCutIn := binAmplitude(t, x, start, n, kCut)
	aKeepIn := binAmplitude(t, x, start, n, kKeep)
	aCutOut := binAmplitude(t, out, start, n, kCut)
	aKeepOut := binAmplitude(t, out, start, n, kKeep)
	t.Logf("amplitudes in:  cut=%.4f keep=%.4f; out: cut=%.4f keep=%.4f", aCutIn, aKeepIn, aCutOut, aKeepOut)

	if aCutIn < 0.4 || aKeepIn < 0.4 {
		t.Fatalf("input measurement off: cut %.4f keep %.4f", aCutIn, aKeepIn)
	}
	if r := aCutOut / aCutIn; r > 0.2 {
		t.Errorf("target band not suppressed: cut ratio %.3f (out %.4f / in %.4f), want <= 0.2", r, aCutOut, aCutIn)
	}
	if r := aKeepOut / aKeepIn; r < 0.85 {
		t.Errorf("preserved band damaged: keep ratio %.3f (out %.4f / in %.4f), want >= 0.85", r, aKeepOut, aKeepIn)
	}
	if aKeepOut <= aCutOut {
		t.Errorf("discrimination lost: keep out %.4f <= cut out %.4f", aKeepOut, aCutOut)
	}
}

// TestSpectralDenoiseBoundedSuppression checks that the per-bin gain never
// cuts deeper than MaxAttenuationDB and that a band sitting exactly at the
// learned floor is driven to the configured floor rather than zeroed.
func TestSpectralDenoiseBoundedSuppression(t *testing.T) {
	const rate = 16000.0
	const n = 1024
	const kCut = 64
	const fCut = float64(kCut) * rate / n
	cfg := NoiseReduceConfig{FrameSize: n}

	noise := toneHz(2*int(rate), rate, fCut, 0.5)
	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	// The signal is the learned tone itself, so every frame's cut bin sits
	// on the estimated floor and the gain law asks for the bound.
	x := toneHz(int(1.5*rate), rate, fCut, 0.5)

	for _, att := range []float64{6, 12, 24} {
		g := DefaultNoiseGainConfig()
		g.MaxAttenuationDB = att
		g.Smoothing = 0 // immediate gains; the steady tone settles on frame one
		out, err := DenoiseProfile[float64](x, p, g)
		if err != nil {
			t.Fatal(err)
		}
		const start = 8192
		aIn := binAmplitude(t, x, start, n, kCut)
		aOut := binAmplitude(t, out, start, n, kCut)
		ratio := aOut / aIn
		floor := math.Pow(10, -att/20)
		t.Logf("MaxAttenuationDB=%v: cut ratio %.4f, gain floor %.4f", att, ratio, floor)
		if ratio > floor*1.6 {
			t.Errorf("att %v dB: suppression weaker than configured bound: ratio %.3f > floor %.3f*1.6", att, ratio, floor)
		}
		if ratio < floor*0.4 {
			t.Errorf("att %v dB: suppression exceeds the bounded floor: ratio %.3f < floor %.3f*0.4", att, ratio, floor)
		}
	}
}

// TestSpectralDenoiserBlockEquivalence verifies that feeding the same signal
// through a streaming SpectralDenoiser in arbitrary block sizes — including
// one-sample blocks and blocks that cross frame/hop boundaries — reproduces
// the whole-signal DenoiseProfile result sample for sample, at both widths.
func TestSpectralDenoiserBlockEquivalence(t *testing.T) {
	const rate = 16000.0
	const n = 1024
	cfg := NoiseReduceConfig{FrameSize: n}
	fCut := 1000.0
	fKeep := 2500.0

	noise := toneHz(32000, rate, fCut, 0.5)
	x := dualTone(30000, rate, fCut, fKeep, 0.5) // 30000 is not a frame multiple

	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	gain := DefaultNoiseGainConfig()
	whole, err := DenoiseProfile[float64](x, p, gain)
	if err != nil {
		t.Fatal(err)
	}

	blocks := []int{1, 2, 3, 5, 7, 16, 63, 127, 512, 1000, 1024, 3333, 12345}
	for _, bs := range blocks {
		blocked := runDenoiseBlocked(t, p, gain, x, bs)
		assertFloat64Close(t, blocked, whole, 1e-12)
	}

	// Reset restarts the same stream state; a second blocked run matches.
	d, err := NewSpectralDenoiser[float64](p, gain)
	if err != nil {
		t.Fatal(err)
	}
	var again []float64
	for off := 0; off < len(x); off += 137 {
		src := x[off:min(off+137, len(x))]
		dst := make([]float64, d.OutputLen(len(src)))
		nw := d.Process(dst, src)
		again = append(again, dst[:nw]...)
	}
	tail := make([]float64, d.FlushLen())
	again = append(again, tail[:d.Flush(tail)]...)
	assertFloat64Close(t, again, whole, 1e-12)
	d.Reset()
	again = again[:0]
	for off := 0; off < len(x); off += 137 {
		src := x[off:min(off+137, len(x))]
		dst := make([]float64, d.OutputLen(len(src)))
		nw := d.Process(dst, src)
		again = append(again, dst[:nw]...)
	}
	tail = make([]float64, d.FlushLen())
	again = append(again, tail[:d.Flush(tail)]...)
	assertFloat64Close(t, again, whole, 1e-12)

	// float32: whole and every blocked split widen the same samples and narrow
	// the same float64 result, so the []float32 outputs are bit-identical.
	noise32 := make([]float32, len(noise))
	x32 := make([]float32, len(x))
	for i := range noise {
		noise32[i] = float32(noise[i])
	}
	for i := range x {
		x32[i] = float32(x[i])
	}
	p32, err := EstimateNoiseProfile[float32](noise32, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	whole32, err := DenoiseProfile[float32](x32, p32, gain)
	if err != nil {
		t.Fatal(err)
	}
	for _, bs := range []int{1, 333, 1024, 5000} {
		blocked32 := runDenoiseBlocked(t, p32, gain, x32, bs)
		if len(blocked32) != len(whole32) {
			t.Fatalf("float32 block %d: length %d want %d", bs, len(blocked32), len(whole32))
		}
		for i := range whole32 {
			if blocked32[i] != whole32[i] {
				t.Errorf("float32 block %d differs at %d: %v vs whole %v", bs, i, blocked32[i], whole32[i])
				break
			}
		}
	}
}

// TestSpectralDenoiserSampleRates runs the discrimination scenario at several
// sample rates with the automatic frame size, choosing frequencies exactly on
// bin centers for each resolved frame.
func TestSpectralDenoiserSampleRates(t *testing.T) {
	cases := []struct {
		rate        float64
		wantFrame   int
		kCut, kKeep int
	}{
		{8000, 256, 16, 48},
		{16000, 512, 32, 64},
		{32000, 1024, 32, 128},
		{44100, 2048, 32, 128},
		{48000, 2048, 64, 160},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("rate%.0f", tc.rate), func(t *testing.T) {
			cfg := NoiseReduceConfig{} // FrameSize zero -> auto from rate
			fCut := float64(tc.kCut) * tc.rate / float64(tc.wantFrame)
			fKeep := float64(tc.kKeep) * tc.rate / float64(tc.wantFrame)

			noise := toneHz(int(tc.rate), tc.rate, fCut, 0.5) // 1 s
			x := dualTone(int(1.5*tc.rate), tc.rate, fCut, fKeep, 0.5)

			p, err := EstimateNoiseProfile[float64](noise, tc.rate, cfg)
			if err != nil {
				t.Fatal(err)
			}
			if p.FrameSize != tc.wantFrame {
				t.Fatalf("auto frame %d, want %d", p.FrameSize, tc.wantFrame)
			}
			out, err := DenoiseProfile[float64](x, p, DefaultNoiseGainConfig())
			if err != nil {
				t.Fatal(err)
			}
			if len(out) != len(x) {
				t.Fatalf("length %d want %d", len(out), len(x))
			}
			start := int(tc.rate / 2)
			aCutIn := binAmplitude(t, x, start, tc.wantFrame, tc.kCut)
			aKeepIn := binAmplitude(t, x, start, tc.wantFrame, tc.kKeep)
			aCutOut := binAmplitude(t, out, start, tc.wantFrame, tc.kCut)
			aKeepOut := binAmplitude(t, out, start, tc.wantFrame, tc.kKeep)
			t.Logf("cut %.3f->%.3f (%.2f), keep %.3f->%.3f (%.2f)",
				aCutIn, aCutOut, aCutOut/aCutIn, aKeepIn, aKeepOut, aKeepOut/aKeepIn)
			if aCutOut > 0.35*aCutIn {
				t.Errorf("cut band ratio %.3f, want <= 0.35", aCutOut/aCutIn)
			}
			if aKeepOut < 0.8*aKeepIn {
				t.Errorf("keep band ratio %.3f, want >= 0.8", aKeepOut/aKeepIn)
			}
		})
	}
}

// TestSpectralDenoiserDegenerateInputs covers silence, silent/short training
// clips, bad rates and geometry, bad gain settings and non-finite material.
// Invalid inputs must fail with an error (or a panic on the streaming Process,
// which has no error return); valid degenerate cases must stay finite and
// keep their length.
func TestSpectralDenoiserDegenerateInputs(t *testing.T) {
	const rate = 16000.0
	const n = 1024
	cfg := NoiseReduceConfig{FrameSize: n}
	noise := toneHz(32000, rate, 1000, 0.5)
	x := dualTone(24000, rate, 1000, 2500, 0.5)
	gain := DefaultNoiseGainConfig()

	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Pure-silence signal: same length, exact zeros, no error.
	silence := make([]float64, 8192)
	out, err := DenoiseProfile[float64](silence, p, gain)
	if err != nil {
		t.Fatalf("silent signal rejected: %v", err)
	}
	if len(out) != len(silence) {
		t.Fatalf("silence length %d want %d", len(out), len(silence))
	}
	if peak(out) != 0 {
		t.Errorf("silent signal came back with peak %v", peak(out))
	}

	// A silent noise clip estimates a zero floor; with nothing learned the
	// signal is passed through (the gain law never amplifies).
	silentNoise := make([]float64, 8192)
	p0, err := EstimateNoiseProfile[float64](silentNoise, rate, cfg)
	if err != nil {
		t.Fatalf("silent noise clip rejected: %v", err)
	}
	for k, v := range p0.NoisePower {
		if v != 0 {
			t.Fatalf("silent profile bin %d power %v", k, v)
		}
	}
	passthrough, err := DenoiseProfile[float64](x, p0, gain)
	if err != nil {
		t.Fatal(err)
	}
	var maxDiff float64
	for i := range x {
		maxDiff = max(maxDiff, math.Abs(passthrough[i]-x[i]))
	}
	if maxDiff > 1e-8 {
		t.Errorf("zero-floor profile altered the signal by up to %g", maxDiff)
	}

	// Empty and too-short training clips are explicit failures, through both
	// the profiler and the one-shot Denoise entry.
	for _, bad := range [][]float64{
		nil,
		make([]float64, 10),
		toneHz(100, rate, 1000, 0.5), // shorter than one 1024 frame
	} {
		if _, err := EstimateNoiseProfile[float64](bad, rate, cfg); err == nil {
			t.Errorf("noise clip of %d samples accepted", len(bad))
		}
		if _, err := Denoise[float64](x, bad, rate, cfg); err == nil {
			t.Errorf("Denoise accepted noise clip of %d samples", len(bad))
		}
	}

	// Bad sample rates.
	for _, badRate := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := EstimateNoiseProfile[float64](noise, badRate, cfg); err == nil {
			t.Errorf("rate %v accepted", badRate)
		}
	}

	// Bad frame geometry.
	for _, badCfg := range []NoiseReduceConfig{
		{FrameSize: 3},
		{FrameSize: 1000}, // not a power of two
		{FrameSize: 1 << 17},
		{FrameSize: 1024, Hop: 2048}, // hop wider than a frame
		{FrameSize: 1024, Hop: -1},   // negative hop
	} {
		if _, err := EstimateNoiseProfile[float64](noise, rate, badCfg); err == nil {
			t.Errorf("config %+v accepted", badCfg)
		}
	}
	// An all-zero custom window is finite and geometrically valid; the engine
	// must stay finite (edge normalization guards the zero envelope).
	zeroWin := NoiseReduceConfig{FrameSize: 256, Window: func(dst []float64) {
		for i := range dst {
			dst[i] = 0
		}
	}}
	if pz, err := EstimateNoiseProfile[float64](noise[:4096], rate, zeroWin); err != nil {
		t.Errorf("zero window profile: %v", err)
	} else if _, err := DenoiseProfile[float64](x[:4096], pz, gain); err != nil {
		t.Errorf("zero window denoise: %v", err)
	}

	// Bad gain settings.
	for _, badGain := range []NoiseGainConfig{
		{MaxAttenuationDB: -3},
		{MaxAttenuationDB: math.NaN()},
		{NoiseMarginDB: -1},
		{OverSubtract: 20},
		{Smoothing: 1},
		{Smoothing: -0.2},
		{Smoothing: math.Inf(1)},
	} {
		if _, err := NewSpectralDenoiser[float64](p, badGain); err == nil {
			t.Errorf("gain config %+v accepted", badGain)
		}
		if _, err := DenoiseProfile[float64](x, p, badGain); err == nil {
			t.Errorf("DenoiseProfile accepted gain config %+v", badGain)
		}
	}

	// Nil profile and empty signal.
	if _, err := DenoiseProfile[float64](x, nil, gain); err == nil {
		t.Error("nil profile accepted")
	}
	if _, err := DenoiseProfile[float64](nil, p, gain); err == nil {
		t.Error("empty signal accepted")
	}

	// Non-finite material is rejected by the error-returning entries.
	badSignal := append([]float64{}, x...)
	badSignal[5000] = math.NaN()
	if _, err := DenoiseProfile[float64](badSignal, p, gain); err == nil {
		t.Error("NaN signal accepted")
	}
	badSignal[5000] = math.Inf(1)
	if _, err := DenoiseProfile[float64](badSignal, p, gain); err == nil {
		t.Error("Inf signal accepted")
	}
	badNoise := append([]float64{}, noise...)
	badNoise[7] = math.Inf(1)
	if _, err := EstimateNoiseProfile[float64](badNoise, rate, cfg); err == nil {
		t.Error("non-finite noise clip accepted")
	}

	// The streaming entry has no error return, so it fails loudly with a
	// panic instead of letting NaN into the transform state.
	d, err := NewSpectralDenoiser[float64](p, gain)
	if err != nil {
		t.Fatal(err)
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("SpectralDenoiser.Process with a NaN sample did not panic")
			}
		}()
		dst := make([]float64, d.OutputLen(4))
		d.Process(dst, []float64{1, 2, math.NaN(), 4})
	}()
}

// TestSpectralDenoiserStrongTransient puts a loud impulse in the middle of the
// dual-tone signal. The output must stay finite and full length, must not
// explode, and the transient must remain audible/visible rather than being
// flattened by the noise gate. Blocked and whole processing still agree.
func TestSpectralDenoiserStrongTransient(t *testing.T) {
	const rate = 16000.0
	const n = 1024
	cfg := NoiseReduceConfig{FrameSize: n}
	noise := toneHz(32000, rate, 1000, 0.5) // learned band = 1000 Hz
	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}

	L := 24000
	x := dualTone(L, rate, 1000, 2500, 0.35)
	imp := L / 2
	x[imp] += 3.0 // strong single-sample transient on top of the tones

	out, err := DenoiseProfile[float64](x, p, DefaultNoiseGainConfig())
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != L {
		t.Fatalf("length %d want %d", len(out), L)
	}
	for i, v := range out {
		if !finiteFloat(v) {
			t.Fatalf("non-finite output at %d", i)
		}
	}
	if p := peak(out); p > 10 {
		t.Errorf("output peak %v suggests amplification/explosion", p)
	}

	lo, hi := max(0, imp-256), min(L, imp+256)
	var localPeak float64
	for i := lo; i < hi; i++ {
		localPeak = max(localPeak, math.Abs(out[i]))
	}
	t.Logf("transient window peak: input %.3f output %.3f", math.Abs(x[imp]), localPeak)
	if localPeak < 0.5 {
		t.Errorf("strong transient was suppressed away: local output peak %.3f", localPeak)
	}

	blocked := runDenoiseBlocked(t, p, DefaultNoiseGainConfig(), x, 137)
	assertFloat64Close(t, blocked, out, 1e-12)
}

// TestSpectralDenoiserACHumBands mirrors the recorded-air-conditioner case:
// at 48 kHz with the automatic 2048-point frame, the independent noise clip
// is a stable mains hum with harmonics on several low bins, and the recording
// adds two program tones (a speech/music stand-in). Every learned hum band is
// pushed down while both program bands stay; the blocked and whole results
// still agree.
func TestSpectralDenoiserACHumBands(t *testing.T) {
	const rate = 48000.0
	const n = 2048
	cfg := NoiseReduceConfig{} // automatic frame -> 2048 at 48 kHz

	// Hum components exactly on bins 2, 4 and 6 (46.875 / 93.75 / 140.625 Hz).
	humBins := []int{2, 4, 6}
	humAmp := map[int]float64{2: 0.25, 4: 0.15, 6: 0.1}
	hum := func(length int) []float64 {
		out := make([]float64, length)
		for _, k := range humBins {
			f := float64(k) * rate / n
			tone := toneHz(length, rate, f, humAmp[k])
			for i := range out {
				out[i] += tone[i]
			}
		}
		return out
	}

	noise := hum(int(2 * rate)) // 2 s of the noise-only bed
	const prog1, prog2 = 16, 48 // 375 Hz and 1125 Hz program tones
	progAmp := map[int]float64{prog1: 0.4, prog2: 0.35}
	L := int(2 * rate)
	x := hum(L)
	for _, k := range []int{prog1, prog2} {
		f := float64(k) * rate / n
		tone := toneHz(L, rate, f, progAmp[k])
		for i := range x {
			x[i] += tone[i]
		}
	}

	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.FrameSize != n {
		t.Fatalf("auto frame = %d, want %d", p.FrameSize, n)
	}
	out, err := DenoiseProfile[float64](x, p, DefaultNoiseGainConfig())
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != L {
		t.Fatalf("length %d want %d", len(out), L)
	}
	start := int(rate) // 1 s in, well settled
	for _, k := range humBins {
		aIn := binAmplitude(t, x, start, n, k)
		aOut := binAmplitude(t, out, start, n, k)
		t.Logf("hum bin %d: %.4f -> %.4f (ratio %.3f)", k, aIn, aOut, aOut/aIn)
		if aOut > 0.3*aIn {
			t.Errorf("hum bin %d not suppressed: ratio %.3f", k, aOut/aIn)
		}
	}
	for _, k := range []int{prog1, prog2} {
		aIn := binAmplitude(t, x, start, n, k)
		aOut := binAmplitude(t, out, start, n, k)
		t.Logf("program bin %d: %.4f -> %.4f (ratio %.3f)", k, aIn, aOut, aOut/aIn)
		if aOut < 0.85*aIn {
			t.Errorf("program bin %d damaged: ratio %.3f", k, aOut/aIn)
		}
	}

	blocked := runDenoiseBlocked(t, p, DefaultNoiseGainConfig(), x, 777)
	assertFloat64Close(t, blocked, out, 1e-12)
}

// TestSpectralDenoiserConvenienceEntry checks that Denoise, which profiles the
// noise clip itself, agrees with profiling once and calling DenoiseProfile.
func TestSpectralDenoiserConvenienceEntry(t *testing.T) {
	const rate = 16000.0
	gain := DefaultNoiseGainConfig()
	cfg := NoiseReduceConfig{FrameSize: 1024, NoiseGainConfig: gain}
	noise := toneHz(32000, rate, 1000, 0.5)
	x := dualTone(20000, rate, 1000, 2500, 0.5)

	viaDenoise, err := Denoise[float64](x, noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	p, err := EstimateNoiseProfile[float64](noise, rate, cfg)
	if err != nil {
		t.Fatal(err)
	}
	viaProfile, err := DenoiseProfile[float64](x, p, gain)
	if err != nil {
		t.Fatal(err)
	}
	assertFloat64Close(t, viaDenoise, viaProfile, 0)
}
