package fingerprint

import (
	"math"
	"testing"
)

// tone returns delay seconds of silence followed by a ramp-free sinusoid at
// hz and amplitude amp lasting n samples. It is the building block for every
// signal in this file, so two recordings of the same "prompt" differ only in
// the arguments that a fingerprint is meant to ignore: the delay and the amp.
func tone(rate, delay, hz, amp float64, n int) []float64 {
	lead := int(math.Round(delay * rate))
	x := make([]float64, lead+n)
	for i := range n {
		x[lead+i] = amp * math.Sin(2*math.Pi*hz*float64(i)/rate)
	}
	return x
}

// concat joins blocks, which is how the prompt sequences are assembled.
func concat(blocks ...[]float64) []float64 {
	var x []float64
	for _, b := range blocks {
		x = append(x, b...)
	}
	return x
}

// silence is n seconds of zeros at rate.
func silence(rate, sec float64) []float64 {
	return make([]float64, int(math.Round(sec*rate)))
}

// prompt is the fixed two-tone sequence: 697 Hz for 0.20 s, a 30 ms gap, then
// 1209 Hz for 0.25 s, with a little tail. The two tones differ in frequency
// and in length, so the sequence is not a periodic rhythm that a fingerprint
// could align at more than one offset.
func prompt(rate, delay, amp float64) []float64 {
	return concat(
		tone(rate, delay, 697, amp, int(math.Round(0.20*rate))),
		silence(rate, 0.03),
		tone(rate, 0, 1209, amp, int(math.Round(0.25*rate))),
		silence(rate, 0.03),
	)
}

const testRate = 8000

// analyzePrompt is Analyze with the package defaults, which every match test
// in this file uses unless it is exercising an option.
func analyzePrompt(t *testing.T, x []float64, rate float64) *Fingerprint {
	t.Helper()
	fp, err := Analyze(x, Options{Rate: rate})
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	return fp
}

// TestMatchOffsetUnderGainAndSilence is the requirement in one test: the same
// prompt recorded once flat and once at a quarter the level with 280 ms of
// leading silence added still matches, and the reported offset is that
// silence. Nothing in the fingerprint may depend on an absolute amplitude or
// on where in the recording the sound starts.
func TestMatchOffsetUnderGainAndSilence(t *testing.T) {
	const wantOffset = 0.28
	q := analyzePrompt(t, prompt(testRate, 0.02, 1), testRate)
	r := analyzePrompt(t, prompt(testRate, 0.30, 0.25), testRate)

	res := Match(q, r)
	if !res.Matched {
		t.Fatalf("a gain of 4 and 280 ms of leading silence broke the match: %+v", res)
	}
	if res.Matches < 3 {
		t.Fatalf("matched with only %d pairs: %+v", res.Matches, res)
	}
	if math.Abs(res.Offset-wantOffset) > 0.002 {
		t.Fatalf("offset %g, want %g: %+v", res.Offset, wantOffset, res)
	}
	if res.Query.Pairs != len(q.Pairs) || res.Ref.Pairs != len(r.Pairs) {
		t.Fatalf("result carried peer counts %+v, want %d and %d pairs", res, len(q.Pairs), len(r.Pairs))
	}
}

// TestMatchOffsetIsSymmetric checks the sign convention: Offset is how much
// later the reference's copy starts, so adding the silence to the query instead
// flips it.
func TestMatchOffsetIsSymmetric(t *testing.T) {
	plain := prompt(testRate, 0, 1)
	late := prompt(testRate, 0.5, 1)
	a := analyzePrompt(t, plain, testRate)
	b := analyzePrompt(t, late, testRate)

	// A pair's time comes off a frame, so the offset is only as precise as one
	// hop; the copy was delayed by 0.5 s to the sample.
	tolerance := float64(a.Layout.Hop) / a.Layout.Rate
	if got := Match(a, b).Offset; math.Abs(got-0.5) > tolerance {
		t.Fatalf("reference delayed by 0.5 s reported offset %g", got)
	}
	if got := Match(b, a).Offset; math.Abs(got+0.5) > tolerance {
		t.Fatalf("query delayed by 0.5 s reported offset %g", got)
	}
}

// TestMatchRejectsDifferentSound requires no match between two prompts that
// share no frequencies: a token every pair could collide was not evidence.
func TestMatchRejectsDifferentSound(t *testing.T) {
	q := analyzePrompt(t, prompt(testRate, 0, 1), testRate)
	r := analyzePrompt(t, concat(
		tone(testRate, 0.1, 500, 1, int(math.Round(0.20*testRate))),
		silence(testRate, 0.03),
		tone(testRate, 0, 1500, 1, int(math.Round(0.25*testRate))),
	), testRate)

	res := Match(q, r)
	if res.Matched {
		t.Fatalf("two different prompts matched: %+v", res)
	}
	if res.Votes != 0 {
		t.Fatalf("%d pairs collided between different sounds: %+v", res.Votes, res)
	}
}

// TestRepeatedRhythmIsDeterministic aligns a single burst inside a reference
// that repeats it. Every repeat is an equally good offset, so the answer may
// not be matched, and running it again -- including from maps that iterate in
// a different order -- may not change any field.
func TestRepeatedRhythmIsDeterministic(t *testing.T) {
	const rate = 8000
	burst := func() []float64 {
		return concat(
			tone(rate, 0, 697, 1, int(math.Round(0.10*rate))),
			tone(rate, 0, 1209, 1, int(math.Round(0.10*rate))),
			silence(rate, 0.10),
		)
	}
	ref := concat(burst(), burst(), burst(), burst(), burst())
	q := analyzePrompt(t, burst(), rate)
	r := analyzePrompt(t, ref, rate)

	first := Match(q, r)
	if first.Matched {
		t.Fatalf("a rhythm repeating at several equal offsets was called a match: %+v", first)
	}
	for i := range 20 {
		if again := Match(q, r); again != first {
			t.Fatalf("run %d gave %+v, first run gave %+v", i, again, first)
		}
	}
	// The smallest absolute offset is the tie-break, so the answer is a repeat
	// at or near the start whichever repeat the map visited last.
	if got, tol := math.Abs(first.Offset), float64(q.Layout.Hop)/q.Layout.Rate; got > tol {
		t.Fatalf("equal repeats selected offset %g, want one within %g of zero", first.Offset, tol)
	}
}

// TestEmptyInputs covers the degenerate recordings the package promises not to
// fail on: silence, a clip shorter than a frame, and comparing two of them.
func TestEmptyInputs(t *testing.T) {
	for _, tc := range []struct {
		name string
		x    []float64
	}{
		{"nil", nil},
		{"empty", []float64{}},
		{"shorter than a frame", make([]float64, 100)},
		{"silence", make([]float64, testRate)},
	} {
		fp, err := Analyze(tc.x, Options{Rate: testRate})
		if err != nil {
			t.Fatalf("%s: Analyze: %v", tc.name, err)
		}
		if len(fp.Peaks) != 0 || len(fp.Pairs) != 0 {
			t.Fatalf("%s: %d peaks and %d pairs from nothing", tc.name, len(fp.Peaks), len(fp.Pairs))
		}
		// Whatever the reference is, an empty query is no match and no error.
		res := Match(fp, fp)
		if res.Matched || res.Matches != 0 || res.Votes != 0 || res.Confidence != 0 {
			t.Fatalf("%s: matching emptiness gave %+v", tc.name, res)
		}
	}
}

// TestShortClipHasNoOutOfRangePeaks feeds clips one sample longer than the
// frame and other lengths that leave a partial tail, and requires every peak
// to sit inside the clip and inside the band. A frame is only transformed when
// it fits, so the tail cannot be read past the end.
func TestShortClipHasNoOutOfRangePeaks(t *testing.T) {
	const rate = 8000
	clip := concat(
		tone(rate, 0.01, 1000, 1, int(math.Round(0.35*rate))),
		// A tail shorter than a frame after the last full one.
		tone(rate, 0, 2000, 1, 300),
	)
	fp, err := Analyze(clip, Options{Rate: rate})
	if err != nil {
		t.Fatal(err)
	}
	dur := float64(len(clip)) / rate
	for i, p := range fp.Peaks {
		if p.Time < 0 || p.Time > dur {
			t.Fatalf("peak %d at time %g is outside the %g s clip", i, p.Time, dur)
		}
		if p.Freq < fp.Layout.LowHz || p.Freq > fp.Layout.HighHz {
			t.Fatalf("peak %d at %g Hz is outside the band %g..%g", i, p.Freq, fp.Layout.LowHz, fp.Layout.HighHz)
		}
	}
}

// TestOptionsAreValidated runs every option that can make a layout unusable
// through Analyze and requires an error, then checks that the defaults resolve
// to the documented values.
func TestOptionsAreValidated(t *testing.T) {
	valid := Options{Rate: testRate}
	for _, tc := range []struct {
		name string
		opt  Options
	}{
		{"zero rate", Options{}},
		{"negative rate", Options{Rate: -1}},
		{"infinite rate", Options{Rate: math.Inf(1)}},
		{"band low above high", Options{Rate: testRate, Bands: Bands{Low: 3000, High: 300}}},
		{"band above Nyquist", Options{Rate: testRate, Bands: Bands{Low: 4000, High: 5000}}},
		{"negative band", Options{Rate: testRate, Bands: Bands{Low: -10, High: 3000}}},
		{"negative frame", Options{Rate: testRate, Frame: -1}},
		{"one-point frame", Options{Rate: testRate, Frame: 1}},
		{"frame not a power of two", Options{Rate: testRate, Frame: 100}},
		{"negative hop", Options{Rate: testRate, Hop: -1}},
		{"negative peaks", Options{Rate: testRate, MaxPeaks: -1}},
		{"negative floor", Options{Rate: testRate, PeakFloor: -5}},
		{"negative pairs", Options{Rate: testRate, PairsPerPeak: -1}},
		{"negative min dt", Options{Rate: testRate, MinDt: -1}},
		{"zero max dt", Options{Rate: testRate, MaxDt: -1}},
		{"dt range reversed", Options{Rate: testRate, MinDt: 1, MaxDt: 0.5}},
		{"dt shorter than a hop", Options{Rate: testRate, Frame: 8, Hop: 8, MaxDt: 0.0001}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Analyze(make([]float64, testRate), tc.opt); err == nil {
				t.Fatalf("Analyze accepted %+v", tc.opt)
			}
		})
	}

	l, err := newLayout(valid)
	if err != nil {
		t.Fatal(err)
	}
	if l.MaxPeaks != defaultMaxPeaks || l.PeakDB != defaultPeakDB ||
		l.DtMin != 0 || l.Pairs != defaultPairs ||
		l.LowHz != defaultLowHz || l.HighHz != defaultHighHz ||
		l.Hop != l.Frame/4 {
		t.Fatalf("defaults resolved to %+v", l)
	}
}

// TestBandLimitsPeaks picks peaks in a narrow band around one tone and requires
// that no peak from a second, out-of-band tone survives -- neither as a peak
// nor as the target of a pair.
func TestBandLimitsPeaks(t *testing.T) {
	const rate = 8000
	x := concat(
		tone(rate, 0, 500, 1, int(math.Round(0.2*rate))),
		tone(rate, 0, 2500, 1, int(math.Round(0.2*rate))),
	)
	wide, err := Analyze(x, Options{Rate: rate})
	if err != nil {
		t.Fatal(err)
	}
	narrow, err := Analyze(x, Options{Rate: rate, Bands: Bands{Low: 1800, High: 3200}})
	if err != nil {
		t.Fatal(err)
	}
	if len(narrow.Peaks) == 0 {
		t.Fatal("the narrow band found no peaks around the 2500 Hz tone")
	}
	for i, p := range narrow.Peaks {
		if p.Freq < 1800 || p.Freq > 3200 {
			t.Fatalf("peak %d at %g Hz survived a band of 1800..3200", i, p.Freq)
		}
	}
	// The wide fingerprint should have the 500 Hz tone too, so the bands really
	// differ rather than the tone being absent from both.
	var lowInWide bool
	for _, p := range wide.Peaks {
		if p.Freq < 700 {
			lowInWide = true
		}
	}
	if !lowInWide {
		t.Fatal("no peak below 700 Hz in the wide fingerprint, so the band test proves nothing")
	}
}

// TestPairSpacingIsRespected checks each pair against the configured Dt range,
// in frames, on every option combination a caller is likely to use.
func TestPairSpacingIsRespected(t *testing.T) {
	const rate = 8000
	x := concat(
		tone(rate, 0, 697, 1, int(math.Round(0.3*rate))),
		tone(rate, 0, 1209, 1, int(math.Round(0.3*rate))),
	)
	for _, opt := range []Options{
		{Rate: rate},
		{Rate: rate, MinDt: 0.02, MaxDt: 0.15},
		{Rate: rate, MinDt: 0.1, MaxDt: 0.1},
		{Rate: rate, PairsPerPeak: 1, MaxDt: 0.1},
		{Rate: rate, PairsPerPeak: 8, MaxDt: 0.2},
	} {
		fp, err := Analyze(x, opt)
		if err != nil {
			t.Fatalf("%+v: %v", opt, err)
		}
		for i, p := range fp.Pairs {
			if p.Dt < fp.Layout.DtMin || p.Dt > fp.Layout.DtMax {
				t.Fatalf("%+v: pair %d has Dt %d, outside %d..%d",
					opt, i, p.Dt, fp.Layout.DtMin, fp.Layout.DtMax)
			}
			// A pair with Dt 0 is two peaks of one frame, and they share its
			// center time; any later frame is strictly later.
			if p.Dt > 0 && p.T2 <= p.T1 {
				t.Fatalf("%+v: pair %d has target time %g not after anchor %g", opt, i, p.T2, p.T1)
			}
			if p.Dt < 0 {
				t.Fatalf("%+v: pair %d has a negative gap", opt, i)
			}
		}
		// Each peak may anchor at most PairsPerPeak pairs.
		anchors := make(map[int]int)
		for _, p := range fp.Pairs {
			anchors[peakIndexByTime(fp, p.T1, p.F1)]++
		}
		for anchor, n := range anchors {
			if n > fp.Layout.Pairs {
				t.Fatalf("%+v: peak %d anchored %d pairs, more than %d",
					opt, anchor, n, fp.Layout.Pairs)
			}
		}
	}
}

// peakIndexByTime finds the peak a pair's anchor refers to, for the anchor
// count test. Pairs are made from peaks strictly in order, so the first peak at
// the anchor's time and frequency is the one.
func peakIndexByTime(fp *Fingerprint, time, freq float64) int {
	for i, p := range fp.Peaks {
		if p.Time == time && p.Freq == freq {
			return i
		}
	}
	return -1
}

// TestGainIsIgnored requires that scaling the whole recording by any factor
// leaves the peak and pair sets unchanged, since the floor is relative to each
// frame's own level. This is the property that makes a louder and a quieter
// copy of a prompt the same fingerprint.
func TestGainIsIgnored(t *testing.T) {
	const rate = 8000
	base := concat(
		tone(rate, 0.1, 697, 1, int(math.Round(0.2*rate))),
		tone(rate, 0.1, 1209, 1, int(math.Round(0.2*rate))),
	)
	ref, err := Analyze(base, Options{Rate: rate})
	if err != nil {
		t.Fatal(err)
	}
	for _, amp := range []float64{0.001, 0.01, 0.1, 1, 10} {
		scaled := make([]float64, len(base))
		for i, v := range base {
			scaled[i] = amp * v
		}
		got, err := Analyze(scaled, Options{Rate: rate})
		if err != nil {
			t.Fatal(err)
		}
		if len(got.Peaks) != len(ref.Peaks) || len(got.Pairs) != len(ref.Pairs) {
			t.Fatalf("gain %g: %d peaks and %d pairs, want %d and %d",
				amp, len(got.Peaks), len(got.Pairs), len(ref.Peaks), len(ref.Pairs))
		}
		for i := range ref.Peaks {
			if got.Peaks[i].Frame != ref.Peaks[i].Frame || got.Peaks[i].Bin != ref.Peaks[i].Bin {
				t.Fatalf("gain %g: peak %d moved from frame %d bin %d to frame %d bin %d",
					amp, i, ref.Peaks[i].Frame, ref.Peaks[i].Bin, got.Peaks[i].Frame, got.Peaks[i].Bin)
			}
		}
		res := Match(got, ref)
		if !res.Matched || math.Abs(res.Offset) > 1e-9 {
			t.Fatalf("gain %g: matching a scaled copy of itself gave %+v", amp, res)
		}
	}
}

// TestAnalyzeDeterministic requires byte-identical fingerprints from repeated
// runs over the same input, including one with a spectrum dense enough to tie.
func TestAnalyzeDeterministic(t *testing.T) {
	const rate = 8000
	var x []float64
	// Several close tones create equal-height candidates that the peak selection
	// and ordering have to break the same way every time.
	for _, hz := range []float64{690, 700, 710, 1180, 1200, 1220} {
		x = concat(x, tone(rate, 0.01, hz, 1, int(math.Round(0.2*rate))), silence(rate, 0.05))
	}
	first, err := Analyze(x, Options{Rate: rate})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 20 {
		again, err := Analyze(x, Options{Rate: rate})
		if err != nil {
			t.Fatal(err)
		}
		if len(again.Peaks) != len(first.Peaks) || len(again.Pairs) != len(first.Pairs) {
			t.Fatalf("run %d differs in size from the first", i)
		}
		for j := range first.Peaks {
			if again.Peaks[j] != first.Peaks[j] {
				t.Fatalf("run %d: peak %d is %+v, first run had %+v", i, j, again.Peaks[j], first.Peaks[j])
			}
		}
		for j := range first.Pairs {
			if again.Pairs[j] != first.Pairs[j] {
				t.Fatalf("run %d: pair %d is %+v, first run had %+v", i, j, again.Pairs[j], first.Pairs[j])
			}
		}
	}
}

// TestOptionsChangeLayout verifies each option is actually applied rather than
// ignored: the layout it resolves to is what the peaks obey.
func TestOptionsChangeLayout(t *testing.T) {
	const rate = 8000
	x := concat(
		tone(rate, 0, 697, 1, int(math.Round(0.4*rate))),
		tone(rate, 0, 1209, 1, int(math.Round(0.4*rate))),
	)
	fp, err := Analyze(x, Options{
		Rate:         rate,
		Bands:        Bands{Low: 400, High: 2000},
		Frame:        256,
		Hop:          16,
		MaxPeaks:     2,
		PeakFloor:    20,
		MinDt:        0.05,
		MaxDt:        0.3,
		PairsPerPeak: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	l := fp.Layout
	if l.Frame != 256 || l.Hop != 16 || l.MaxPeaks != 2 || l.PeakDB != 20 ||
		l.LowHz != 400 || l.HighHz != 2000 || l.Pairs != 2 || l.BinHz != float64(rate)/256 {
		t.Fatalf("layout did not take the options: %+v", l)
	}
	if want := int(math.Round(0.05 * rate / 16)); l.DtMin != want {
		t.Fatalf("DtMin is %d frames, want %d", l.DtMin, want)
	}
	if want := int(math.Round(0.3 * rate / 16)); l.DtMax != want {
		t.Fatalf("DtMax is %d frames, want %d", l.DtMax, want)
	}
	perFrame := make(map[int]int)
	for _, p := range fp.Peaks {
		perFrame[p.Frame]++
	}
	for frame, n := range perFrame {
		if n > 2 {
			t.Fatalf("frame %d contributed %d peaks, more than MaxPeaks 2", frame, n)
		}
	}
}
