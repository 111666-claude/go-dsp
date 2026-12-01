package dsp

import (
	"math"
	"math/rand"
	"testing"
)

func rampFrames[T Float](n int, step float64) []T {
	out := make([]T, n)
	for i := range out {
		out[i] = T(step * float64(i))
	}
	return out
}

// runBlocked feeds a stream to a fresh Declicker in blocks of blockSize and
// returns the assembled output and the events emitted across the calls.
func runBlocked[T Float](t *testing.T, src []T, cfg DeclickConfig, blockSize int) ([]T, []ClickInterval) {
	t.Helper()
	d, err := NewDeclicker[T](cfg)
	if err != nil {
		t.Fatal(err)
	}
	var out []T
	var events []ClickInterval
	for off := 0; off < len(src); {
		n := min(blockSize, len(src)-off)
		dst := make([]T, d.OutputLen(n))
		got := d.Process([][]T{dst}, [][]T{src[off : off+n]})
		out = append(out, dst[:got]...)
		events = append(events, d.Events()...)
		off += n
	}
	flushSize := d.Retained()
	dst := make([]T, flushSize)
	got := d.Flush([][]T{dst})
	if got != len(dst) {
		t.Fatalf("Flush wrote %d of %d", got, len(dst))
	}
	out = append(out, dst[:got]...)
	events = append(events, d.Events()...)
	return out, events
}

func TestDeclickRepairsRampSpikesAndBlockedEquivalence(t *testing.T) {
	const blockSize = 20
	cfg := DefaultDeclickConfig()
	clean := rampFrames[float64](64, 0.01)
	damaged := append([]float64(nil), clean...)
	// A spike on the eighth sample, and one straddling the block
	// boundary between frames 19 and 20.
	damaged[7] = 9
	damaged[19] += 6
	damaged[20] -= 6

	whole := make([]float64, len(damaged))
	events, err := Declick([][]float64{whole}, [][]float64{damaged}, cfg)
	if err != nil {
		t.Fatal(err)
	}

	for _, block := range []int{1, 3, 7, blockSize, 33, 100} {
		blocked, blockEvents := runBlocked(t, damaged, cfg, block)

		if len(blocked) != len(clean) {
			t.Fatalf("block %d: got %d frames, want %d", block, len(blocked), len(clean))
		}
		if len(blockEvents) != len(events) {
			t.Fatalf("block %d: %d blocked events, whole had %d (%v vs %v)",
				block, len(blockEvents), len(events), blockEvents, events)
		}
		for i := range events {
			if blockEvents[i] != events[i] {
				t.Errorf("block %d: event %d is %+v, whole had %+v",
					block, i, blockEvents[i], events[i])
			}
		}
		for i := range clean {
			if math.Abs(whole[i]-clean[i]) > 1e-12 {
				t.Errorf("block %d: whole repair at %d = %v, want ramp %v",
					block, i, whole[i], clean[i])
			}
			if math.Abs(blocked[i]-whole[i]) > 1e-12 {
				t.Errorf("block %d: blocked output at %d = %v, whole gave %v",
					block, i, blocked[i], whole[i])
			}
		}
	}

	// Same scenario at float32, where only the spike sites may change and the
	// repaired ramp matches the original within rounding.
	cfg = DefaultDeclickConfig()
	clean32 := rampFrames[float32](64, 0.01)
	damaged32 := append([]float32(nil), clean32...)
	damaged32[7] = 9
	damaged32[19] += 6
	damaged32[20] -= 6
	whole32 := make([]float32, len(damaged32))
	if _, err := Declick([][]float32{whole32}, [][]float32{damaged32}, cfg); err != nil {
		t.Fatal(err)
	}
	blocked32, _ := runBlocked(t, damaged32, cfg, blockSize)
	for i := range clean32 {
		if d := math.Abs(float64(whole32[i]) - float64(clean32[i])); d > 2e-6 {
			t.Errorf("float32 whole repair at %d = %v, want %v (delta %v)", i, whole32[i], clean32[i], d)
		}
		if blocked32[i] != whole32[i] {
			t.Errorf("float32 block %d differs from whole at %d: %v vs %v",
				blockSize, i, blocked32[i], whole32[i])
		}
	}
}

func TestDeclickOnlyTouchesRepairedIntervals(t *testing.T) {
	cfg := DefaultDeclickConfig()
	clean := rampFrames[float64](80, 0.02)
	damaged := append([]float64(nil), clean...)
	damaged[40] = 50
	out := make([]float64, len(damaged))
	events, err := Declick([][]float64{out}, [][]float64{damaged}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 1 || !events[0].Repaired || events[0].Start != 40 || events[0].End != 41 {
		t.Fatalf("events = %+v, want one repaired single-frame click at 40", events)
	}
	for i := range damaged {
		if i >= events[0].Start && i < events[0].End {
			continue
		}
		if out[i] != damaged[i] {
			t.Errorf("frame %d outside the repaired interval changed: %v to %v", i, damaged[i], out[i])
		}
	}

	// In-place operation must give the same result.
	inPlace := append([]float64(nil), damaged...)
	if _, err = Declick([][]float64{inPlace}, [][]float64{inPlace}, cfg); err != nil {
		t.Fatal(err)
	}
	for i := range inPlace {
		if inPlace[i] != out[i] {
			t.Fatalf("in-place output at %d = %v, want %v", i, inPlace, out[i])
		}
	}
}

func TestDeclickPreservesStepsAndDrumHits(t *testing.T) {
	cfg := DefaultDeclickConfig()
	src := make([]float64, 120)
	for i := range src {
		switch {
		case i >= 30 && i < 60:
			src[i] = 0.8 // a clean step up
		case i >= 60:
			src[i] = -0.8 // and back down, like a drum attack and decay edge
		}
	}
	original := append([]float64(nil), src...)
	out := make([]float64, len(src))
	events, err := Declick([][]float64{out}, [][]float64{src}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for i := range original {
		if out[i] != original[i] {
			t.Fatalf("step edge at %d was modified: %v to %v", i, original[i], out[i])
		}
	}
	for _, ev := range events {
		if ev.Repaired {
			t.Errorf("step reported as a repaired click: %+v", ev)
		}
	}

	// A real click just after the step is still repaired, and the step stays.
	damaged := append([]float64(nil), original...)
	damaged[45] = 5
	out2 := make([]float64, len(damaged))
	events2, err := Declick([][]float64{out2}, [][]float64{damaged}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	var repaired *ClickInterval
	for i := range events2 {
		if events2[i].Repaired {
			repaired = &events2[i]
		}
	}
	if repaired == nil || repaired.Start != 45 || repaired.End != 46 {
		t.Fatalf("events = %+v, want a repaired click at 45", events2)
	}
	for i := range original {
		if i == 45 {
			continue
		}
		if out2[i] != original[i] {
			t.Errorf("frame %d changed outside the click: %v to %v", i, original[i], out2[i])
		}
	}
}

func TestDeclickSilenceAndNonFinite(t *testing.T) {
	cfg := DefaultDeclickConfig()

	// A spike in pure digital silence is caught through the absolute floor.
	silent := make([]float64, 60)
	spiked := append([]float64(nil), silent...)
	spiked[30] = 2
	out := make([]float64, len(spiked))
	events, err := Declick([][]float64{out}, [][]float64{spiked}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 1 || !events[0].Repaired {
		t.Fatalf("silence spike events = %+v", events)
	}
	if out[30] != 0 {
		t.Errorf("silence spike repaired to %v, want 0", out[30])
	}
	for i := range silent {
		if i == 30 {
			continue
		}
		if out[i] != 0 {
			t.Errorf("silence frame %d changed to %v", i, out[i])
		}
	}

	// Interior non-finite samples are flagged and interpolated over.
	ramp := rampFrames[float64](60, 0.01)
	corrupt := append([]float64(nil), ramp...)
	corrupt[25] = math.NaN()
	corrupt[26] = math.Inf(1)
	out2 := make([]float64, len(corrupt))
	events2, err := Declick([][]float64{out2}, [][]float64{corrupt}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(events2) != 1 || !events2[0].Repaired ||
		events2[0].Start != 25 || events2[0].End != 27 {
		t.Fatalf("non-finite run events = %+v", events2)
	}
	for i := 25; i < 27; i++ {
		if math.Abs(out2[i]-ramp[i]) > 1e-12 {
			t.Errorf("frame %d repaired to %v, want %v", i, out2[i], ramp[i])
		}
	}

	// A non-finite sample with no two-sided anchor cannot be repaired or
	// faked: it is reported and left in place.
	edge := rampFrames[float64](10, 0.01)
	edge[0] = math.NaN()
	out3 := make([]float64, len(edge))
	events3, err := Declick([][]float64{out3}, [][]float64{edge}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(events3) != 1 || events3[0].Repaired {
		t.Fatalf("edge non-finite events = %+v, want one unrepaired interval", events3)
	}
	if !math.IsNaN(out3[0]) {
		t.Errorf("edge NaN was replaced by %v, want it left alone", out3[0])
	}
}

func TestDeclickConsecutiveClicksAndLongBursts(t *testing.T) {
	cfg := DefaultDeclickConfig()
	clean := rampFrames[float64](100, 0.01)

	// Consecutive spike samples form one run up to MaxRun and are repaired.
	damaged := append([]float64(nil), clean...)
	damaged[50] += 7
	damaged[51] -= 7
	damaged[52] += 7
	out := make([]float64, len(damaged))
	events, err := Declick([][]float64{out}, [][]float64{damaged}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 1 || !events[0].Repaired || events[0].Start != 50 || events[0].End != 53 {
		t.Fatalf("consecutive click events = %+v", events)
	}
	for i := 50; i < 53; i++ {
		if math.Abs(out[i]-clean[i]) > 1e-12 {
			t.Errorf("frame %d repaired to %v, want %v", i, out[i], clean[i])
		}
	}

	// A burst longer than MaxRun is reported, not interpolated and not hidden.
	longBurst := append([]float64(nil), clean...)
	for i := 70; i < 70+cfg.MaxRun+1; i++ {
		longBurst[i] = 100
	}
	out2 := make([]float64, len(longBurst))
	events2, err := Declick([][]float64{out2}, [][]float64{longBurst}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	repaired := false
	for _, ev := range events2 {
		if ev.Repaired {
			repaired = true
		}
		if ev.Start == 70 && (ev.Repaired || ev.End != 70+cfg.MaxRun+1) {
			t.Errorf("long burst event %+v: want unrepaired run of %d frames", ev, cfg.MaxRun+1)
		}
	}
	if repaired {
		t.Errorf("a burst over MaxRun was repaired: %+v", events2)
	}
	for i := 70; i < 70+cfg.MaxRun+1; i++ {
		if out2[i] != 100 {
			t.Errorf("unrepairable frame %d changed to %v, want it untouched", i, out2[i])
		}
	}
}

func TestDeclickChannelsStayAligned(t *testing.T) {
	cfg := DefaultDeclickConfig()
	const n = 90
	left := rampFrames[float64](n, 0.01)
	right := rampFrames[float64](n, 0.005)
	left[44] = 8 // only the left channel carries the click
	originalRight := append([]float64(nil), right...)

	outL := make([]float64, n)
	outR := make([]float64, n)
	events, err := Declick([][]float64{outL, outR}, [][]float64{left, right}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 1 || !events[0].Repaired || events[0].Start != 44 || events[0].End != 45 {
		t.Fatalf("events = %+v", events)
	}
	for i := range originalRight {
		if outR[i] != originalRight[i] {
			t.Errorf("clean right channel changed at %d: %v to %v", i, originalRight[i], outR[i])
		}
	}

	// The streaming version reports the same absolute frame through block edges.
	d, err := NewDeclicker[float64](cfg)
	if err != nil {
		t.Fatal(err)
	}
	var gotL, gotR []float64
	var streamed []ClickInterval
	for off := 0; off < n; {
		k := min(17, n-off)
		room := d.OutputLen(k)
		dstL, dstR := make([]float64, room), make([]float64, room)
		got := d.Process([][]float64{dstL, dstR}, [][]float64{left[off : off+k], right[off : off+k]})
		gotL = append(gotL, dstL[:got]...)
		gotR = append(gotR, dstR[:got]...)
		streamed = append(streamed, d.Events()...)
		off += k
	}
	flushN := d.Retained()
	dstL, dstR := make([]float64, flushN), make([]float64, flushN)
	f := d.Flush([][]float64{dstL, dstR})
	gotL = append(gotL, dstL[:f]...)
	gotR = append(gotR, dstR[:f]...)
	streamed = append(streamed, d.Events()...)
	if len(gotL) != n || len(gotR) != n {
		t.Fatalf("streamed %d/%d frames, want %d", len(gotL), len(gotR), n)
	}
	if len(streamed) != 1 || streamed[0] != events[0] {
		t.Fatalf("streamed events = %+v, want %+v", streamed, events)
	}
	for i := range gotL {
		if gotL[i] != outL[i] {
			t.Errorf("left frame %d: streamed %v, whole %v", i, gotL[i], outL[i])
		}
		if gotR[i] != outR[i] {
			t.Errorf("right frame %d: streamed %v, whole %v", i, gotR[i], outR[i])
		}
	}
}

func TestDeclickRandomizedBlockEquivalence(t *testing.T) {
	cfg := DefaultDeclickConfig()
	src := sineF64(1000, 0.02)
	// Sprinkle isolated and adjacent spikes at varied positions.
	for _, p := range []int{0, 1, 5, 120, 121, 499, 500, 501, 998, 999} {
		src[p] += 4 * (1 - 2*float64(p%2))
	}
	whole := make([]float64, len(src))
	wholeEvents, err := Declick([][]float64{whole}, [][]float64{src}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, block := range []int{1, 2, 5, 16, 17, 31, 64, 250, 1000} {
		out, events := runBlocked(t, src, cfg, block)
		if len(out) != len(whole) {
			t.Fatalf("block %d: %d frames, want %d", block, len(out), len(whole))
		}
		for i := range whole {
			if out[i] != whole[i] {
				t.Fatalf("block %d differs at frame %d: %v vs %v", block, i, out[i], whole[i])
			}
		}
		if len(events) != len(wholeEvents) {
			t.Fatalf("block %d: %d events, want %d (%v vs %v)", block, len(events), len(wholeEvents), events, wholeEvents)
		}
		for i := range events {
			if events[i] != wholeEvents[i] {
				t.Errorf("block %d event %d: %+v vs %+v", block, i, events[i], wholeEvents[i])
			}
		}
	}
}

// TestDeclickPropertyWholeMatchesBlocked builds random signals — ramps,
// steps, sines, silence and noise — with random isolated and adjacent spikes,
// then checks every block split against the whole-signal pass bit for bit.
func TestDeclickPropertyWholeMatchesBlocked(t *testing.T) {
	rng := rand.New(rand.NewSource(20261202))
	for trial := 0; trial < 40; trial++ {
		cfg := DeclickConfig{
			Threshold: 4 + rng.Float64()*8,
			MaxRun:    1 + rng.Intn(5),
			Context:   1 + rng.Intn(20),
			Floor:     1e-7,
		}
		n := 200 + rng.Intn(400)
		src := make([]float64, n)
		switch trial % 4 {
		case 0:
			for i := range src {
				src[i] = 0.01 * float64(i)
			}
		case 1:
			for i := range src {
				src[i] = math.Sin(2 * math.Pi * (0.005 + rng.Float64()*0.05) * float64(i))
			}
		case 2:
			for i := range src {
				if i > n/3 {
					src[i] = 0.6
				}
				if i > 2*n/3 {
					src[i] = -0.6
				}
			}
		default:
			for i := range src {
				src[i] = rng.NormFloat64() * 0.01
			}
		}
		// Random clicks, occasionally two or three samples long.
		for clicks := rng.Intn(8); clicks > 0; clicks-- {
			p := rng.Intn(n)
			run := 1 + rng.Intn(3)
			for k := 0; k < run && p+k < n; k++ {
				src[p+k] += (1 + rng.Float64()*9) * (1 - 2*float64(rng.Intn(2)))
			}
		}
		whole := make([]float64, n)
		wholeEvents, err := Declick([][]float64{whole}, [][]float64{src}, cfg)
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		for _, block := range []int{1, 2, cfg.Context, cfg.Context + 1, 7, 50, n} {
			out, events := runBlocked(t, src, cfg, block)
			if len(out) != n {
				t.Fatalf("trial %d block %d: %d frames, want %d", trial, block, len(out), n)
			}
			for i := range out {
				if out[i] != whole[i] {
					t.Fatalf("trial %d block %d frame %d: %v vs whole %v", trial, block, i, out[i], whole[i])
				}
			}
			if len(events) != len(wholeEvents) {
				t.Fatalf("trial %d block %d: %d events, want %d", trial, block, len(events), len(wholeEvents))
			}
			for i := range events {
				if events[i] != wholeEvents[i] {
					t.Fatalf("trial %d block %d event %d: %+v vs whole %+v", trial, block, i, events[i], wholeEvents[i])
				}
			}
		}
	}
}

func TestDeclickConfigValidation(t *testing.T) {
	base := DefaultDeclickConfig()
	for _, bad := range []DeclickConfig{
		{Threshold: 0, MaxRun: 2, Context: 4, Floor: 0},
		{Threshold: 6, MaxRun: 0, Context: 4, Floor: 0},
		{Threshold: 6, MaxRun: 2, Context: 0, Floor: 0},
		{Threshold: math.NaN(), MaxRun: 2, Context: 4, Floor: 0},
		{Threshold: 6, MaxRun: 2, Context: 4, Floor: -1},
	} {
		if _, err := Declick[float64](nil, [][]float64{{1}}, bad); err == nil {
			t.Errorf("config %+v accepted", bad)
		}
		if _, err := NewDeclicker[float32](bad); err == nil {
			t.Errorf("streaming config %+v accepted", bad)
		}
	}
	if err := base.check(); err != nil {
		t.Fatalf("default config rejected: %v", err)
	}
}

func TestDeclickClickAtLookaheadBoundary(t *testing.T) {
	cfg := DefaultDeclickConfig() // Context 16
	clean := rampFrames[float64](40, 0.01)
	damaged := append([]float64(nil), clean...)
	// A click exactly where a block of 20 frames puts the lookahead boundary
	// (limit = 20 - 16 = 4 is reached earlier; here the click sits at frame 19,
	// the last frame of the first block).
	damaged[19] = 7
	whole := make([]float64, len(damaged))
	wholeEvents, err := Declick([][]float64{whole}, [][]float64{damaged}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	out, events := runBlocked(t, damaged, cfg, 20)
	if len(out) != len(whole) {
		t.Fatalf("%d blocked frames, want %d", len(out), len(whole))
	}
	for i := range whole {
		if out[i] != whole[i] {
			t.Errorf("frame %d: blocked %v, whole %v", i, out[i], whole[i])
		}
	}
	if len(events) != len(wholeEvents) {
		t.Fatalf("%d blocked events, whole had %d", len(events), len(wholeEvents))
	}
	for i := range events {
		if events[i] != wholeEvents[i] {
			t.Errorf("event %d: blocked %+v, whole %+v", i, events[i], wholeEvents[i])
		}
	}
	for i := range clean {
		if math.Abs(out[i]-clean[i]) > 1e-12 {
			t.Errorf("frame %d repaired to %v, want ramp %v", i, out[i], clean[i])
		}
	}
}

func TestDeclickerResetAndReuse(t *testing.T) {
	cfg := DefaultDeclickConfig()
	first := rampFrames[float64](50, 0.01)
	first[25] = 6
	out1, ev1 := runBlocked(t, first, cfg, 11)

	d, err := NewDeclicker[float64](cfg)
	if err != nil {
		t.Fatal(err)
	}
	d.Reset() // resetting an unused stream is harmless
	var got []float64
	var events []ClickInterval
	for off := 0; off < len(first); {
		k := min(11, len(first)-off)
		dst := make([]float64, d.OutputLen(k))
		n := d.Process([][]float64{dst}, [][]float64{first[off : off+k]})
		got = append(got, dst[:n]...)
		events = append(events, d.Events()...)
		off += k
	}
	flush := make([]float64, d.Retained())
	f := d.Flush([][]float64{flush})
	got = append(got, flush[:f]...)
	events = append(events, d.Events()...)
	if len(got) != len(out1) {
		t.Fatalf("got %d frames, want %d", len(got), len(out1))
	}
	for i := range out1 {
		if got[i] != out1[i] {
			t.Errorf("frame %d: %v, want %v", i, got[i], out1[i])
		}
	}
	if len(events) != len(ev1) {
		t.Fatalf("events = %+v, want %+v", events, ev1)
	}
	for i := range events {
		if events[i] != ev1[i] {
			t.Errorf("event %d = %+v, want %+v", i, events[i], ev1[i])
		}
	}

	// After Reset the stream restarts at absolute frame zero.
	d.Reset()
	if d.Retained() != 0 || d.OutputLen(10) != 10 {
		t.Fatalf("reset left state: retained %d, outputlen %d", d.Retained(), d.OutputLen(10))
	}
	if ev := d.Events(); ev != nil {
		t.Fatalf("reset left events: %+v", ev)
	}
	out2, _ := runBlocked(t, first, cfg, 11)
	for i := range out1 {
		if out2[i] != out1[i] {
			t.Fatalf("reused stream differs at %d: %v vs %v", i, out2[i], out1[i])
		}
	}
}

func TestDeclickEmptyAndPanics(t *testing.T) {
	cfg := DefaultDeclickConfig()

	// Empty planes are a valid no-op.
	if events, err := Declick([][]float64{{}}, [][]float64{{}}, cfg); err != nil || len(events) != 0 {
		t.Fatalf("empty plane: events %+v, err %v", events, err)
	}
	// No channels is an error, not a panic.
	if _, err := Declick[float64](nil, nil, cfg); err == nil {
		t.Error("nil channels accepted")
	}
	// Unequal plane lengths are reported.
	if _, err := Declick([][]float64{make([]float64, 3), make([]float64, 2)},
		[][]float64{{1, 2, 3}, {1, 2}}, cfg); err == nil {
		t.Error("unequal plane lengths accepted")
	}

	var panics []string
	mustPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				panics = append(panics, name)
			}
		}()
		fn()
	}
	// Whole-signal: mismatched channel count and a short dst.
	mustPanic("channel mismatch", func() {
		Declick([][]float64{{0, 0}}, [][]float64{{0, 0}, {0, 0}}, cfg)
	})
	mustPanic("short dst", func() {
		Declick([][]float64{{0}}, [][]float64{{0, 1, 2}}, cfg)
	})
	// Streaming: a short dst, a channel-count change and zero channels.
	d, err := NewDeclicker[float64](cfg)
	if err != nil {
		t.Fatal(err)
	}
	// Fill the lookahead first, so a later call really does emit and exercises
	// the dst-length check.
	d.Process([][]float64{make([]float64, d.OutputLen(cfg.Context+1))},
		[][]float64{make([]float64, cfg.Context+1)})
	mustPanic("stream short dst", func() {
		room := d.OutputLen(20)
		if room == 0 {
			t.Fatal("test setup: no frames would be written")
		}
		d.Process([][]float64{make([]float64, room-1)}, [][]float64{make([]float64, 20)})
	})
	d2, _ := NewDeclicker[float64](cfg)
	src := make([]float64, 30)
	d2.Process([][]float64{make([]float64, d2.OutputLen(30))}, [][]float64{src})
	mustPanic("channel count change", func() {
		d2.Process([][]float64{make([]float64, 4), make([]float64, 4)},
			[][]float64{make([]float64, 4), make([]float64, 4)})
	})
	mustPanic("zero channels", func() {
		d3, _ := NewDeclicker[float64](cfg)
		d3.Process(nil, [][]float64{})
	})
	if len(panics) != 0 {
		t.Errorf("expected panics that did not happen: %v", panics)
	}
}
