package analysis

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"samuelks.com/dsp"
)

// rectWindow is the unit window: it leaves a frame untouched, so a unit
// impulse's transform is flat and its spectral flux is exactly one in the one
// frame that contains it and zero everywhere else. That makes the known-position
// tests analytic rather than approximate.
func rectWindow(w []float64) {
	for i := range w {
		w[i] = 1
	}
}

// impulseSignal places unit impulses at the given sample positions.
func impulseSignal(n int, at ...int) []float64 {
	x := make([]float64, n)
	for _, p := range at {
		x[p] = 1
	}
	return x
}

// frameStart returns the start of the frame that contains sample p. Frames
// begin at multiples of hop and each spans size samples, so the first frame
// reaching p starts at ceil((p-size+1)/hop)*hop, clamped to zero.
func frameStart(p, size, hop int) int64 {
	if p < size {
		return 0
	}
	q := (p - size + 1 + hop - 1) / hop
	return int64(q * hop)
}

// onsetOpt is the shared framing of the known-position tests: a rectangular
// window so flux is exact, with no minimum interval beyond the frame grid.
func onsetOpt() OnsetOptions {
	return OnsetOptions{
		STFTOptions:    STFTOptions{Size: 512, Hop: 128, Window: rectWindow},
		MinIntervalSec: 0,
	}
}

// TestOnsetTwoKnownPulses is the primary check: two impulses at known positions
// must come back as exactly two events, each on the start of the frame that
// contains the impulse, each with the unit strength the rectangular window
// guarantees. The second impulse sits in the final frame, so it exists only
// because Close accepts a last frame on the threshold alone -- a tail impact
// that was missed would show as one event.
func TestOnsetTwoKnownPulses(t *testing.T) {
	const rate = 8000.0
	const hop = 128
	// 2500 samples apart is wider than the 250 ms (15 frame) history window, so
	// the first pulse has aged out before the second is judged.
	const p1, p2 = 2000, 4500
	x := impulseSignal(5100, p1, p2)

	track, err := OnsetTrackOf(x, rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	if len(track.Events) != 2 {
		t.Fatalf("got %d events %v, want 2", len(track.Events), track.Events)
	}
	// A rectangular window means each sample belongs to exactly one frame, so a
	// one-sample impulse lights only the frame that contains it.
	wantSample := func(p int) int64 { return frameStart(p, 512, 128) }
	for i, p := range []int{p1, p2} {
		ev := track.Events[i]
		if want := wantSample(p); ev.Sample != want {
			t.Errorf("event %d at sample %d, want %d (impulse at %d)", i, ev.Sample, want, p)
		}
		if ev.Time != float64(ev.Sample)/rate {
			t.Errorf("event %d time %g, want %g", i, ev.Time, float64(ev.Sample)/rate)
		}
		if math.Abs(ev.Strength-1) > 1e-12 {
			t.Errorf("event %d strength %.12g, want 1", i, ev.Strength)
		}
	}
	// Events stay in stream order and never share a time.
	if track.Events[1].Sample <= track.Events[0].Sample {
		t.Errorf("events are out of order: %v", track.Events)
	}
}

// TestOnsetChunkingInvariant is the streaming guarantee: cutting the input into
// arbitrary blocks, including blocks of one sample and blocks wider than a
// frame, must not change a single event. The same frames are transformed in the
// same order, so exact equality is the right comparison.
func TestOnsetChunkingInvariant(t *testing.T) {
	const rate = 8000.0
	x := impulseSignal(4000, 600, 2000, 3300)
	want, err := OnsetTrackOf(x, rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	for _, block := range []int{1, 2, 3, 127, 128, 129, 511, 512, 513, 1000, len(x)} {
		b, err := NewOnsetBuilder(rate, onsetOpt())
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < len(x); i += block {
			if err := b.Write(x[i:min(i+block, len(x))]); err != nil {
				t.Fatal(err)
			}
		}
		got, err := b.Close()
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Events, want.Events) {
			t.Errorf("block %d:\n got  %v\n want %v", block, got.Events, want.Events)
		}
	}
}

// TestOnsetSustainedToneFiresOnce is why the detector is not a bare threshold:
// a long steady tone rises once and then holds the same magnitude, so only its
// start is an onset and the continuation must not be reported again.
//
// The tone is bin-centered (an integer number of cycles in a frame), so once it
// is established every frame's spectrum is identical and its flux is exactly
// zero rather than a windowing ripple. That isolates the requirement: nothing
// after the first frame may fire.
func TestOnsetSustainedToneFiresOnce(t *testing.T) {
	const rate = 8000.0
	const n = 4096
	const freq = rate * 28 / 512 // bin 28 of a 512 point frame
	x := make([]float64, n)
	for i := range x {
		x[i] = 0.6 * math.Cos(2*math.Pi*freq*float64(i)/rate)
	}
	track, err := OnsetTrackOf(x, rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	if len(track.Events) != 1 {
		t.Fatalf("a sustained tone gave %d events %v, want exactly one at its start", len(track.Events), track.Events)
	}
	if track.Events[0].Sample != 0 {
		t.Errorf("the onset is at sample %d, want 0", track.Events[0].Sample)
	}
}

// TestOnsetFloorRejectsRipple checks the absolute floor directly. Near silence
// the adaptive mean is effectively zero, so a fixed tiny frame-to-frame flux can
// exceed the relative threshold on its own and become a phantom onset. A floor
// above that flux must suppress it; below the floor nothing fires, and a real
// onset above it still does.
func TestOnsetFloorRejectsRipple(t *testing.T) {
	const rate = 8000.0
	// A bin-centered steady tone: one genuine onset at the start, then flux that
	// is only floating-point dust. A raised floor must leave just that onset.
	const freq = rate * 28 / 512
	x := make([]float64, 4096)
	for i := range x {
		x[i] = 0.6 * math.Cos(2*math.Pi*freq*float64(i)/rate)
	}
	opt := OnsetOptions{
		STFTOptions:    STFTOptions{Size: 512, Hop: 128, Window: dsp.HannWindow[float64]},
		MinIntervalSec: 0,
		Floor:          1e-3,
	}
	track, err := OnsetTrackOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(track.Events) != 1 || track.Events[0].Sample != 0 {
		t.Fatalf("raised floor gave %v, want only the start onset", track.Events)
	}

	// The floor cannot hide a real event: an impulse on silence has flux far
	// above it and still fires.
	pulse := make([]float64, 4096)
	pulse[3000] = 1
	tp, err := OnsetTrackOf(pulse, rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	if len(tp.Events) != 1 {
		t.Fatalf("an impulse above the floor gave %d events %v, want 1", len(tp.Events), tp.Events)
	}
}

// TestOnsetSilenceAndShortInput pins the deterministic edge results. A full
// signal of silence has no rise and reports no events; an input shorter than a
// frame cannot be analyzed at all and is an error rather than a silent empty
// track; so is an empty one.
func TestOnsetSilenceAndShortInput(t *testing.T) {
	const rate = 8000.0
	opt := onsetOpt()

	silent, err := OnsetTrackOf(make([]float64, 4096), rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(silent.Events) != 0 {
		t.Errorf("silence produced events %v, want none", silent.Events)
	}

	for _, n := range []int{0, 1, 511} {
		if _, err := OnsetTrackOf(make([]float64, n), rate, opt); err == nil {
			t.Errorf("%d samples: expected an error for fewer than one frame", n)
		}
	}
}

// TestOnsetMinIntervalMergesARun checks that events closer than the minimum
// interval collapse to one hit -- the strongest peak of the run -- while a
// later hit beyond the interval still reports separately. This is what turns a
// flam and a held note's continued energy into single editable strikes.
func TestOnsetMinIntervalMergesARun(t *testing.T) {
	const rate = 8000.0
	// Two short bursts of impulses, each well under the interval wide, with a
	// gap between them longer than the interval so they stay independent.
	var at []int
	for _, base := range []int{1000, 1100, 1200} {
		at = append(at, base)
	}
	for _, base := range []int{2800, 2900, 3000} {
		at = append(at, base)
	}
	x := impulseSignal(4000, at...)

	opt := onsetOpt()
	opt.MinIntervalSec = 0.1 // 800 samples: longer than each burst, shorter than the gap
	track, err := OnsetTrackOf(x, rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(track.Events) != 2 {
		t.Fatalf("got %d events %v, want 2 (one merged hit per burst)", len(track.Events), track.Events)
	}
	// Each merged hit lands on a frame that holds its burst; the impulses span
	// frames 512..768 and 2304..2560. The two stay at least the interval apart.
	if !(track.Events[0].Sample >= 512 && track.Events[0].Sample <= 768) {
		t.Errorf("first merged hit at %d lies outside its burst", track.Events[0].Sample)
	}
	if !(track.Events[1].Sample >= 2304 && track.Events[1].Sample <= 2560) {
		t.Errorf("second merged hit at %d lies outside its burst", track.Events[1].Sample)
	}
	if gap := track.Events[1].Sample - track.Events[0].Sample; gap < 800 {
		t.Errorf("hits %d samples apart, want at least the 800 sample interval", gap)
	}
}

// TestOnsetMinIntervalBoundary isolates the interval from the peak and
// threshold rules. Two equal impulses are placed five frame starts apart so
// each is its own strict local peak over a silent background and clears the
// adaptive threshold on its own; the only thing that can merge them is the
// interval. An interval wider than their spacing collapses them to one hit, a
// narrower one lets both through. It guards the lazy-flush rule: a strong second
// strike arriving just past a frame boundary is merged or split on the interval
// alone, never dropped.
func TestOnsetMinIntervalBoundary(t *testing.T) {
	const rate = 8000.0
	const hop = 128
	const p1, p2 = 1000, 1000 + 5*hop // containing frames start 640 samples (80 ms) apart
	x := impulseSignal(6000, p1, p2)
	f1, f2 := frameStart(p1, 512, hop), frameStart(p2, 512, hop)
	if f2-f1 != 5*hop {
		t.Fatalf("test setup: frame starts %d samples apart, want %d", f2-f1, 5*hop)
	}
	opt := func(interval float64) OnsetOptions {
		return OnsetOptions{
			STFTOptions:    STFTOptions{Size: 512, Hop: hop, Window: rectWindow},
			MinIntervalSec: interval,
		}
	}

	merged, err := OnsetTrackOf(x, rate, opt(0.1)) // 100 ms > 80 ms spacing
	if err != nil {
		t.Fatal(err)
	}
	if len(merged.Events) != 1 {
		t.Errorf("interval wider than the spacing gave %d events %v, want one merged hit", len(merged.Events), merged.Events)
	}

	split, err := OnsetTrackOf(x, rate, opt(0.05)) // 50 ms < 80 ms spacing
	if err != nil {
		t.Fatal(err)
	}
	if len(split.Events) != 2 {
		t.Fatalf("interval narrower than the spacing gave %d events %v, want two", len(split.Events), split.Events)
	}
	if split.Events[0].Sample != f1 || split.Events[1].Sample != f2 {
		t.Errorf("split hits at %d, %d, want %d, %d", split.Events[0].Sample, split.Events[1].Sample, f1, f2)
	}
}

// TestOnsetAdaptiveThreshold follows a quiet-to-loud change: the local mean
// adapts to the level already playing, so a rise has to beat the recent average
// rather than a fixed floor. A noisy-but-steady signal therefore stays quiet
// while a genuine jump on top of it fires.
func TestOnsetAdaptiveThreshold(t *testing.T) {
	const rate = 8000.0
	r := rand.New(rand.NewPCG(3, 5))
	x := make([]float64, 6000)
	for i := range x {
		// Steady low-level noise, then a single loud impulse on top of it.
		x[i] = 0.02 * r.NormFloat64()
	}
	const pulse = 4200
	x[pulse] = 1.5

	track, err := OnsetTrackOf(x, rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	// The impulse is the only rise that beats the local mean of the noise.
	var hits []int64
	for _, ev := range track.Events {
		if ev.Strength > 0.5 {
			hits = append(hits, ev.Sample)
		}
	}
	if len(hits) != 1 {
		t.Fatalf("got %d strong events %v, want only the impulse near %d", len(hits), hits, pulse)
	}
	wantLo := frameStart(pulse, 512, 128) // the frame containing the impulse
	if hits[0] != wantLo {
		t.Errorf("impulse reported at %d, want %d", hits[0], wantLo)
	}
}

// TestOnsetRateScaling keeps the physical signal fixed and doubles the rate,
// doubling frame and hop to match. The impulses are placed identically in
// seconds, so the reported times must agree across rates even though the sample
// numbers change with the grid; each lands within one frame of its true time.
func TestOnsetRateScaling(t *testing.T) {
	times := []float64{0.25, 0.55}
	mk := func(rate float64, size int) ([]float64, OnsetOptions) {
		hop := size / 4
		x := make([]float64, int(0.8*rate))
		for _, ts := range times {
			x[int(ts*rate)] = 1
		}
		opt := onsetOpt()
		opt.STFTOptions = STFTOptions{Size: size, Hop: hop, Window: rectWindow}
		return x, opt
	}

	x8, o8 := mk(8000, 512)
	t8, err := OnsetTrackOf(x8, 8000, o8)
	if err != nil {
		t.Fatal(err)
	}
	x16, o16 := mk(16000, 1024)
	t16, err := OnsetTrackOf(x16, 16000, o16)
	if err != nil {
		t.Fatal(err)
	}
	if len(t8.Events) != 2 || len(t16.Events) != 2 {
		t.Fatalf("got %d and %d events, want 2 at each rate", len(t8.Events), len(t16.Events))
	}
	for i := range 2 {
		// Same physical onset at both rates: frame duration is 16 ms in each.
		if math.Abs(t8.Events[i].Time-t16.Events[i].Time) > 1e-9 {
			t.Errorf("event %d times differ across rates: %g vs %g", i, t8.Events[i].Time, t16.Events[i].Time)
		}
		// Reported within one frame of the true time, on either side.
		if math.Abs(t8.Events[i].Time-times[i]) > float64(t8.Size)/t8.Rate {
			t.Errorf("event %d at %g s, want within a frame of %g s", i, t8.Events[i].Time, times[i])
		}
	}
}

// TestOnsetBandRestriction narrows the flux to a band: an onset whose energy is
// outside the band must not fire, while one inside it does. Both tones are
// bin-centered and a Hann window is used, so a tone's energy stays in its own
// bins and cannot leak across a band edge.
func TestOnsetBandRestriction(t *testing.T) {
	const rate = 8000.0
	tone := func(bin int) []float64 {
		freq := rate * float64(bin) / 512
		x := make([]float64, 3000)
		for i := range x {
			x[i] = 0.8 * math.Cos(2*math.Pi*freq*float64(i)/rate)
		}
		return x
	}
	opt := OnsetOptions{
		STFTOptions:    STFTOptions{Size: 512, Hop: 128, Window: dsp.HannWindow[float64]},
		MinIntervalSec: 0,
		Floor:          1e-3, // discard sidelobe leakage that lands in the band
		BandLo:         1000,
		BandHi:         3000,
	}

	// Bin 8 is 125 Hz, well below the 1000 Hz lower edge. Its sidelobes that
	// reach the band carry only leakage, below the floor, so nothing fires.
	low, err := OnsetTrackOf(tone(8), rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(low.Events) != 0 {
		t.Errorf("a tone below the band produced %v, want no events", low.Events)
	}
	// Bin 128 is 2000 Hz, inside the band.
	high, err := OnsetTrackOf(tone(128), rate, opt)
	if err != nil {
		t.Fatal(err)
	}
	if len(high.Events) != 1 {
		t.Errorf("a tone in the band produced %d events, want one", len(high.Events))
	}
}

// TestOnsetLocalPeakRejectsValley pins the peak condition itself: after a
// strong onset, a weaker but still above-threshold frame on the descending side
// must not start a second event. Only a frame stronger than both its neighbors
// is an onset, so a one-sided decay is silent even where it clears the
// adaptive mean.
func TestOnsetLocalPeakRejectsValley(t *testing.T) {
	const rate = 8000.0
	// A strong impulse followed by a weaker one three frames later. The second
	// is a descending frame (its flux sits below the recent strong pulse's
	// footprint) and must not report on its own.
	x := make([]float64, 4000)
	x[1000] = 1.0
	x[1000+3*128] = 0.25
	track, err := OnsetTrackOf(x, rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	if len(track.Events) != 1 {
		t.Fatalf("a descending valley produced %d events %v, want only the strong pulse", len(track.Events), track.Events)
	}
	if track.Events[0].Strength < 0.99 {
		t.Errorf("the surviving event has strength %g, want the strong pulse", track.Events[0].Strength)
	}
}

// TestOnsetOptionsRejected checks that bad framing and band parameters have a
// definite error rather than a silent or panicking default.
func TestOnsetOptionsRejected(t *testing.T) {
	good := onsetOpt()
	for _, c := range []struct {
		name string
		rate float64
		opt  OnsetOptions
	}{
		{"zero rate", 0, good},
		{"size one", 8000, OnsetOptions{STFTOptions: STFTOptions{Size: 1}}},
		{"complex framing", 8000, OnsetOptions{STFTOptions: STFTOptions{Complex: true}}},
		{"reversed band", 8000, func() OnsetOptions {
			o := good
			o.BandLo, o.BandHi = 3000, 1000
			return o
		}()},
		{"negative band edge", 8000, func() OnsetOptions {
			o := good
			o.BandLo = -100
			return o
		}()},
	} {
		t.Run(c.name, func(t *testing.T) {
			if _, err := NewOnsetBuilder(c.rate, c.opt); err == nil {
				t.Errorf("expected an error")
			}
		})
	}
}

// TestOnsetReset requires a reset builder to reproduce its first result exactly,
// the same contract every other builder in the package is held to.
func TestOnsetReset(t *testing.T) {
	const rate = 8000.0
	x := impulseSignal(5000, 800, 2400, 4100)
	b, err := NewOnsetBuilder(rate, onsetOpt())
	if err != nil {
		t.Fatal(err)
	}
	run := func() []Onset {
		for _, blk := range unevenBlocks(x) {
			if err := b.Write(blk); err != nil {
				t.Fatal(err)
			}
		}
		tr, err := b.Close()
		if err != nil {
			t.Fatal(err)
		}
		return tr.Events
	}
	first := run()
	b.Reset()
	again := run()
	if !slices.Equal(first, again) {
		t.Errorf("after Reset the events differ\nfirst: %v\nagain: %v", first, again)
	}
}

// BenchmarkOnset measures a full pass over a second of 48 kHz audio at the
// default framing, reported per input sample.
func BenchmarkOnset(b *testing.B) {
	const rate = 48000.0
	x := testSignal(rate, rate)
	opt := OnsetOptions{}
	b.SetBytes(int64(len(x)) * 8)
	b.ResetTimer()
	for range b.N {
		tr, err := OnsetTrackOf(x, rate, opt)
		if err != nil {
			b.Fatal(err)
		}
		if len(tr.Events) == 0 {
			b.Fatal("no onsets found in the benchmark signal")
		}
	}
}
