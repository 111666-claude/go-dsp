package dsp

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// limiterWhole runs a mono stream through one Process and its Flush and
// returns the complete output in stream order.
func limiterWhole[T Sample](t *testing.T, cfg LimiterConfig, in []T) []T {
	t.Helper()
	l, err := NewLimiter[T](cfg)
	if err != nil {
		t.Fatal(err)
	}
	first := make([]T, l.OutputLen(len(in)))
	n := l.Process(first, in)
	out := append([]T{}, first[:n]...)
	tail := make([]T, l.Retained())
	tn := l.Flush(tail)
	return append(out, tail[:tn]...)
}

// limiterChunks runs a mono stream in fixed-length blocks, draining the tail
// with Flush, and returns the concatenated output.
func limiterChunks[T Sample](t *testing.T, cfg LimiterConfig, in []T, block int) []T {
	t.Helper()
	l, err := NewLimiter[T](cfg)
	if err != nil {
		t.Fatal(err)
	}
	var out []T
	for i := 0; i < len(in); i += block {
		ch := in[i:min(i+block, len(in))]
		buf := make([]T, l.OutputLen(len(ch)))
		n := l.Process(buf, ch)
		out = append(out, buf[:n]...)
	}
	tail := make([]T, l.Retained())
	n := l.Flush(tail)
	return append(out, tail[:n]...)
}

// planarChunks runs planar channels in frame blocks and drains with Flush.
func planarChunks[T Sample](t *testing.T, cfg LimiterConfig, src [][]T, block int) [][]T {
	t.Helper()
	l, err := NewLookaheadLimiter[T](cfg)
	if err != nil {
		t.Fatal(err)
	}
	channels := len(src)
	frames := len(src[0])
	out := make([][]T, channels)
	for c := range out {
		out[c] = make([]T, 0, frames)
	}
	for i := 0; i < frames; i += block {
		j := min(i+block, frames)
		ch := make([][]T, channels)
		dst := make([][]T, channels)
		for c := range src {
			ch[c] = src[c][i:j]
			dst[c] = make([]T, l.OutputLen(len(ch[c])))
		}
		n := l.Process(dst, ch)
		for c := range out {
			out[c] = append(out[c], dst[c][:n]...)
		}
	}
	tailN := l.Retained()
	tailDst := make([][]T, channels)
	for c := range tailDst {
		tailDst[c] = make([]T, tailN)
	}
	n := l.Flush(tailDst)
	for c := range out {
		out[c] = append(out[c], tailDst[c][:n]...)
	}
	return out
}

func finiteF64(s []float64) bool {
	for _, v := range s {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func mustPanicLimiter(t *testing.T, name string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: expected a panic", name)
		}
	}()
	fn()
}

// TestLookaheadLimiterFixedControl is the task's fixed comparison:
// [0.5, 0.5, 1.5, 0.5] against a ceiling of 1 with two samples of lookahead.
// The peak at index 2 must be held at the ceiling, the gain must already be
// reduced on the samples before it (a smooth ramp, not a step at the peak),
// and every chunking must reproduce the whole-stream result bit for bit.
func TestLookaheadLimiterFixedControl(t *testing.T) {
	in := []float64{0.5, 0.5, 1.5, 0.5}
	cfg := LimiterConfig{Threshold: 1, Lookahead: 2, Release: 10}

	whole := limiterWhole(t, cfg, in)
	want := []float64{4.0 / 9.0, 7.0 / 18.0, 1.0, 0.3491937636606734}
	if len(whole) != len(in) {
		t.Fatalf("whole output length = %d, want %d (Process prefix + Flush tail)", len(whole), len(in))
	}
	for i, w := range want {
		if math.Abs(whole[i]-w) > 1e-12 {
			t.Errorf("whole[%d] = %.17g, want about %.17g", i, whole[i], w)
		}
	}

	// Requirement 1: the peak never crosses the ceiling, and the injected peak
	// lands exactly on it.
	if p := peak(whole); p > cfg.Threshold {
		t.Errorf("output peak %.17g exceeds threshold %v: %v", p, cfg.Threshold, whole)
	}
	if math.Abs(math.Abs(whole[2])-cfg.Threshold) > 1e-12 {
		t.Errorf("peak frame whole[2] = %.17g, want the ceiling %v", whole[2], cfg.Threshold)
	}

	// The per-frame gains recoverable from the nonzero input: a smooth linear
	// descent 1 -> 8/9 -> 7/9 -> 2/3 across the two pre-peak frames and the
	// peak frame, then release starts on the final sample.
	g0, g1, g2, g3 := whole[0]/in[0], whole[1]/in[1], whole[2]/in[2], whole[3]/in[3]
	if !(g0 < 1 && g1 < g0 && g2 < g1) {
		t.Errorf("pre-peak gains not a smooth descent: g0=%.6f g1=%.6f g2=%.6f", g0, g1, g2)
	}
	if math.Abs(g2-2.0/3.0) > 1e-12 {
		t.Errorf("gain at the peak = %.17g, want 2/3", g2)
	}
	if !(g2 < g3 && g3 < 1) {
		t.Errorf("post-peak gain did not start recovering: g2=%.6f g3=%.6f", g2, g3)
	}
	// Plain output terms: both samples before the peak are already attenuated.
	if !(whole[0] < in[0] && whole[1] < in[1]) {
		t.Errorf("samples before the peak were not attenuated: %v", whole)
	}

	// Requirement 2/3: every block length reproduces the whole result exactly.
	for _, block := range []int{1, 2, 3, 4} {
		got := limiterChunks(t, cfg, in, block)
		if !slices.Equal(got, whole) {
			t.Errorf("block size %d mismatch:\n got %v\nwant %v", block, got, whole)
		}
	}

	// The planar shared-gain API with one channel and the one-shot Limit must
	// give the same sequence.
	dst := [][]float64{make([]float64, len(in))}
	planes, err := Limit[float64](dst, [][]float64{in}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if planes != len(in) {
		t.Fatalf("Limit returned %d frames, want %d", planes, len(in))
	}
	if !slices.Equal(dst[0], whole) {
		t.Errorf("Limit one-shot = %v, want streaming whole %v", dst[0], whole)
	}
	planar := planarChunks[float64](t, cfg, [][]float64{in}, 1)
	if !slices.Equal(planar[0], whole) {
		t.Errorf("planar block=1 = %v, want %v", planar[0], whole)
	}
}

// TestLookaheadLimiterRandomSafetyAndEquivalence hammers the bound and the
// block-independence with random signals, configs and block lengths.
func TestLookaheadLimiterRandomSafetyAndEquivalence(t *testing.T) {
	rng := rand.New(rand.NewPCG(348, 20261202))
	releases := []float64{0.5, 1, 2, 5, 20, 100, 1000}
	for trial := range 3000 {
		cfg := LimiterConfig{
			Threshold: math.Pow(10, rng.Float64()*2-1), // 0.1 .. 100
			Lookahead: rng.IntN(9),                     // 0 .. 8
			Release:   releases[rng.IntN(len(releases))],
		}
		if trial%7 == 0 {
			cfg.Threshold = 1
		}
		n := 1 + rng.IntN(256)
		in := make([]float64, n)
		for i := range in {
			v := (rng.Float64()*2 - 1) * math.Pow(10, rng.Float64()*4-1)
			if rng.Float64() < 0.15 {
				v = (rng.Float64()*2 - 1) * math.Pow(10, rng.Float64()*6)
			}
			in[i] = v
		}
		whole := limiterWhole(t, cfg, in)
		if len(whole) != n {
			t.Fatalf("trial %d: len = %d, want %d", trial, len(whole), n)
		}
		if !finiteF64(whole) {
			t.Fatalf("trial %d: non-finite output for finite input", trial)
		}
		if p := peak(whole); p > cfg.Threshold {
			t.Fatalf("trial %d: peak %.17g > threshold %.17g (L=%d release=%v)\nin=%v\nout=%v",
				trial, p, cfg.Threshold, cfg.Lookahead, cfg.Release, in, whole)
		}
		for _, block := range []int{1, 2, 3, 5, 17, 64, 1000} {
			got := limiterChunks(t, cfg, in, block)
			if !slices.Equal(got, whole) {
				t.Fatalf("trial %d block %d: chunked output differs from whole", trial, block)
			}
		}
	}
}

// TestLookaheadLimiterWidths checks the bound with width-appropriate rounding
// tolerance and bit-exact chunk equivalence at every sample width.
func TestLookaheadLimiterWidths(t *testing.T) {
	cfg := LimiterConfig{Threshold: 1, Lookahead: 3, Release: 8}
	mk := func(n int) []float64 {
		rng := rand.New(rand.NewPCG(7, 99))
		in := make([]float64, n)
		for i := range in {
			in[i] = (rng.Float64()*2 - 1) * 4
			if i == 10 {
				in[i] = 50
			}
		}
		return in
	}
	t.Run("float32", func(t *testing.T) {
		in64 := mk(120)
		in := make([]float32, len(in64))
		for i, v := range in64 {
			in[i] = float32(v)
		}
		whole := limiterWhole(t, cfg, in)
		for _, v := range whole {
			if m := magnitude(v); m > cfg.Threshold*(1+1e-6)+1e-12 {
				t.Errorf("float32 output magnitude %v exceeds ceiling", m)
			}
		}
		for _, b := range []int{1, 4, 31} {
			if got := limiterChunks(t, cfg, in, b); !slices.Equal(got, whole) {
				t.Errorf("float32 block %d differs", b)
			}
		}
	})
	t.Run("complex64", func(t *testing.T) {
		in64 := mk(120)
		in := make([]complex64, len(in64))
		for i, v := range in64 {
			in[i] = complex(float32(v), float32(v/2))
		}
		whole := limiterWhole(t, cfg, in)
		for _, v := range whole {
			if m := magnitude(v); m > cfg.Threshold*(1+1e-6)+1e-12 {
				t.Errorf("complex64 output magnitude %v exceeds ceiling", m)
			}
		}
		if got := limiterChunks(t, cfg, in, 7); !slices.Equal(got, whole) {
			t.Error("complex64 chunked output differs")
		}
	})
	t.Run("complex128", func(t *testing.T) {
		in64 := mk(120)
		in := make([]complex128, len(in64))
		for i, v := range in64 {
			in[i] = complex(v, v/2)
		}
		whole := limiterWhole(t, cfg, in)
		for _, v := range whole {
			if m := magnitude(v); m > cfg.Threshold*(1+1e-12) {
				t.Errorf("complex128 output magnitude %.17g exceeds ceiling", m)
			}
		}
		if got := limiterChunks(t, cfg, in, 7); !slices.Equal(got, whole) {
			t.Error("complex128 chunked output differs")
		}
	})
}

// TestLookaheadLimiterSharedChannels verifies that planar channels share one
// gain computed from the loudest channel in the window: a quiet channel is
// attenuated by the loud channel's peak, every plane stays bounded, and
// chunking is identical.
func TestLookaheadLimiterSharedChannels(t *testing.T) {
	cfg := LimiterConfig{Threshold: 1, Lookahead: 2, Release: 10}
	// Channel 0 has the big peak at frame 2; channel 1 stays under threshold
	// on its own, so a per-channel limiter would leave it untouched.
	ch0 := []float64{0.2, 0.2, 3.0, 0.2, 0.2, 0.2}
	ch1 := []float64{0.1, 0.1, 0.5, 0.1, 0.1, 0.1}
	src := [][]float64{ch0, ch1}

	dst := [][]float64{make([]float64, len(ch0)), make([]float64, len(ch1))}
	n, err := Limit[float64](dst, src, cfg)
	if err != nil || n != len(ch0) {
		t.Fatalf("Limit: n=%d err=%v", n, err)
	}
	for c, p := range dst {
		if !finiteF64(p) {
			t.Fatalf("channel %d has non-finite output: %v", c, p)
		}
		if p := peak(p); p > cfg.Threshold {
			t.Errorf("channel %d peak %.17g exceeds %v: %v", c, p, cfg.Threshold, p)
		}
	}
	// The loud channel's peak frame is held at the ceiling.
	if math.Abs(dst[0][2]-1) > 1e-12 {
		t.Errorf("loud channel peak = %.17g, want 1", dst[0][2])
	}
	// The quiet channel shares the reduction: at frame 2 its gain equals the
	// loud channel's gain (within rounding), so its 0.5 is pulled well below
	// what its own threshold-only gain of 1 would leave.
	g0 := dst[0][2] / ch0[2]
	g1 := dst[1][2] / ch1[2]
	if math.Abs(g0-g1) > 1e-12 {
		t.Errorf("channels used different gains at the peak: %.17g vs %.17g", g0, g1)
	}
	if dst[1][2] >= ch1[2]*0.9 {
		t.Errorf("quiet channel was not pulled down by the shared gain: out=%v in=%v", dst[1][2], ch1[2])
	}
	// The shared gain also ramps before the peak on both channels.
	if !(dst[0][0] < ch0[0] && dst[1][0] < ch1[0]) {
		t.Errorf("pre-peak shared attenuation missing: %v / %v", dst[0], dst[1])
	}

	for _, block := range []int{1, 2, 3, 6} {
		got := planarChunks[float64](t, cfg, src, block)
		for c := range src {
			if !slices.Equal(got[c], dst[c]) {
				t.Errorf("planar block %d channel %d differs:\n got %v\nwant %v", block, c, got[c], dst[c])
			}
		}
	}

	// Three channels with independent material and a random big peak.
	rng := rand.New(rand.NewPCG(5, 55))
	multi := make([][]float64, 3)
	for c := range multi {
		multi[c] = make([]float64, 100)
		for i := range multi[c] {
			multi[c][i] = (rng.Float64()*2 - 1) * 0.4
		}
		multi[c][40+c] = (rng.Float64()*2 - 1) * 20
	}
	md := [][]float64{make([]float64, 100), make([]float64, 100), make([]float64, 100)}
	if _, err := Limit[float64](md, multi, cfg); err != nil {
		t.Fatal(err)
	}
	for c, p := range md {
		if p := peak(p); p > cfg.Threshold {
			t.Errorf("multi channel %d peak %.17g exceeds ceiling", c, p)
		}
	}
	got := planarChunks[float64](t, cfg, multi, 7)
	for c := range multi {
		if !slices.Equal(got[c], md[c]) {
			t.Errorf("random multi channel %d chunk mismatch", c)
		}
	}
}

// TestLookaheadLimiterQuietPassThrough ensures a signal that never exceeds the
// ceiling is copied through bit-for-bit, including a quiet prefix before a
// later peak and the fully recovered tail after it.
func TestLookaheadLimiterQuietPassThrough(t *testing.T) {
	cfg := LimiterConfig{Threshold: 1, Lookahead: 3, Release: 5}

	quiet := make([]float64, 500)
	for i := range quiet {
		quiet[i] = 0.07*math.Sin(float64(i)*0.31) + 0.02
	}
	got := limiterWhole(t, cfg, quiet)
	if !slices.Equal(got, quiet) {
		for i := range quiet {
			if got[i] != quiet[i] {
				t.Fatalf("quiet signal changed at %d: got %.17g want %.17g (gain %.17g)", i, got[i], quiet[i], got[i]/quiet[i])
			}
		}
	}

	// Two quiet frames before the lookahead window first sees the peak must be
	// untouched; the ramp starts three frames before the peak at index 5.
	withPeak := []float64{0.1, 0.1, 0.1, 0.1, 0.1, 5.0, 0.1, 0.1}
	got = limiterWhole(t, cfg, withPeak)
	if !slices.Equal(got[:2], withPeak[:2]) {
		t.Errorf("quiet prefix before the ramp was altered: %v vs %v", got[:2], withPeak[:2])
	}
	if got[5] > 1+1e-12 {
		t.Errorf("peak not limited: %v", got[5])
	}

	// A long quiet tail after the peak lets the release converge to unity, so
	// the last samples come out exactly as they went in.
	tail := make([]float64, 2000)
	for i := range tail {
		tail[i] = 0.05
	}
	long := append([]float64{0.1, 0.1, 0.1, 0.1, 0.1, 8.0}, tail...)
	got = limiterWhole(t, cfg, long)
	last := len(long) - 200
	if !slices.Equal(got[last:], long[last:]) {
		t.Errorf("recovered quiet tail was not passed through exactly (first diff at %d)", last)
	}
}

// TestLookaheadLimiterZeroLookahead covers L=0: no delay, Process releases
// every sample, the peak is reduced on its own frame, Flush is empty, and
// one-sample blocks match the whole run.
func TestLookaheadLimiterZeroLookahead(t *testing.T) {
	cfg := LimiterConfig{Threshold: 1, Lookahead: 0, Release: 10}
	l, err := NewLimiter[float64](cfg)
	if err != nil {
		t.Fatal(err)
	}
	if l.OutputLen(4) != 4 || l.Retained() != 0 {
		t.Fatalf("zero lookahead: OutputLen(4)=%d Retained=%d, want 4/0", l.OutputLen(4), l.Retained())
	}
	in := []float64{2, 0.5, 3, 0.1}
	out := make([]float64, 4)
	n := l.Process(out, in)
	if n != 4 || l.Retained() != 0 {
		t.Fatalf("Process wrote %d retained %d, want 4/0", n, l.Retained())
	}
	if tn := l.Flush(make([]float64, 0)); tn != 0 {
		t.Errorf("Flush after zero lookahead wrote %d, want 0", tn)
	}
	if math.Abs(out[0]-1) > 1e-12 || math.Abs(out[2]-1) > 1e-12 {
		t.Errorf("zero-lookahead peaks not held at the ceiling: %v", out)
	}
	if p := peak(out); p > 1 {
		t.Errorf("zero-lookahead peak %v exceeds 1", p)
	}
	whole := limiterWhole(t, cfg, in)
	blocked := limiterChunks(t, cfg, in, 1)
	if !slices.Equal(blocked, whole) || !slices.Equal(whole, out) {
		t.Errorf("zero-lookahead chunk/whole mismatch:\n out=%v\nwhole=%v\nblocked=%v", out, whole, blocked)
	}

	// Planar zero lookahead with two channels.
	src := [][]float64{{2, 0.5, 3}, {0.4, 4, 0.2}}
	dst := [][]float64{make([]float64, 3), make([]float64, 3)}
	if _, err := Limit[float64](dst, src, cfg); err != nil {
		t.Fatal(err)
	}
	for c, p := range dst {
		if peak(p) > 1 {
			t.Errorf("planar L=0 channel %d exceeds ceiling: %v", c, p)
		}
	}
}

// TestLookaheadLimiterNonFinite checks NaN/Inf input is handled without
// panicking, keeps every output finite and bounded, and stays chunk-stable.
func TestLookaheadLimiterNonFinite(t *testing.T) {
	cfg := LimiterConfig{Threshold: 1, Lookahead: 2, Release: 10}
	in := []float64{0.5, math.NaN(), 2.0, math.Inf(1), math.Inf(-1), 0.2, 0.3}
	dst := [][]float64{make([]float64, len(in))}
	n, err := Limit[float64](dst, [][]float64{in}, cfg)
	if err != nil || n != len(in) {
		t.Fatalf("Limit non-finite: n=%d err=%v", n, err)
	}
	out := dst[0]
	if !finiteF64(out) {
		t.Fatalf("non-finite input produced non-finite output: %v", out)
	}
	if p := peak(out); p > cfg.Threshold {
		t.Errorf("non-finite run peak %.17g exceeds ceiling: %v", p, out)
	}
	for _, idx := range []int{1, 3, 4} {
		if out[idx] != 0 {
			t.Errorf("non-finite sample at %d written as %v, want bounded silence 0", idx, out[idx])
		}
	}
	blocked := planarChunks[float64](t, cfg, [][]float64{in}, 1)
	if !slices.Equal(blocked[0], out) {
		t.Errorf("non-finite chunked output differs from whole:\n got %v\nwant %v", blocked[0], out)
	}
	mono := limiterWhole(t, cfg, in)
	if !slices.Equal(mono, out) {
		t.Errorf("mono facade differs from planar Limit on non-finite input:\n%v\n%v", mono, out)
	}

	// Complex widths carry the same guarantee.
	cin := []complex128{complex(0.5, 0.1), complex(math.Inf(1), 0), complex(math.NaN(), 1), complex(0.2, 0.2)}
	cout := limiterWhole(t, cfg, cin)
	for _, v := range cout {
		m := magnitude(v)
		if math.IsNaN(m) || math.IsInf(m, 0) || m > cfg.Threshold*(1+1e-12) {
			t.Errorf("complex non-finite run produced bad output %v (mag %v)", v, m)
		}
	}
}

// TestLookaheadLimiterInvalidConfig covers illegal parameters at every
// constructor/entry point and accepts the boundary-valid ones.
func TestLookaheadLimiterInvalidConfig(t *testing.T) {
	bad := []LimiterConfig{
		{}, // zero threshold and release
		{Threshold: 0, Lookahead: 2, Release: 10},
		{Threshold: -1, Lookahead: 2, Release: 10},
		{Threshold: math.NaN(), Lookahead: 2, Release: 10},
		{Threshold: math.Inf(1), Lookahead: 2, Release: 10},
		{Threshold: 1, Lookahead: -1, Release: 10},
		{Threshold: 1, Lookahead: 2, Release: 0},
		{Threshold: 1, Lookahead: 2, Release: -3},
		{Threshold: 1, Lookahead: 2, Release: math.NaN()},
		{Threshold: 1, Lookahead: 2, Release: math.Inf(-1)},
	}
	for i, cfg := range bad {
		if _, err := NewLookaheadLimiter[float64](cfg); err == nil {
			t.Errorf("bad config #%d %+v accepted by NewLookaheadLimiter", i, cfg)
		}
		if _, err := NewLimiter[float32](cfg); err == nil {
			t.Errorf("bad config #%d %+v accepted by NewLimiter", i, cfg)
		}
		if _, err := Limit[float64](nil, nil, cfg); err == nil {
			t.Errorf("bad config #%d %+v accepted by Limit", i, cfg)
		}
	}
	good := []LimiterConfig{
		{Threshold: 1e-300, Lookahead: 0, Release: 1e-300},
		{Threshold: 1e300, Lookahead: 100000, Release: 1e300},
		{Threshold: 0.5, Lookahead: 3, Release: 0.001},
	}
	for i, cfg := range good {
		if _, err := NewLookaheadLimiter[float64](cfg); err != nil {
			t.Errorf("valid config #%d %+v rejected: %v", i, cfg, err)
		}
	}

	// Limit also validates its planes.
	cfg := LimiterConfig{Threshold: 1, Lookahead: 1, Release: 1}
	if _, err := Limit[float64]([][]float64{make([]float64, 2)}, [][]float64{{1, 2, 3}}, cfg); err == nil {
		t.Error("Limit with short dst plane accepted")
	}
	if _, err := Limit[float64]([][]float64{make([]float64, 3), make([]float64, 3)}, [][]float64{{1, 2, 3}, {1, 2}}, cfg); err == nil {
		t.Error("Limit with unequal src planes accepted")
	}
	if _, err := Limit[float64](nil, nil, cfg); err == nil {
		t.Error("Limit with no channels accepted")
	}
}

// TestLookaheadLimiterFlushResetSemantics pins the streaming lifecycle:
// OutputLen is exact, Flush drains Retained, and post-Flush use panics until
// Reset, which reproduces a fresh run.
func TestLookaheadLimiterFlushResetSemantics(t *testing.T) {
	cfg := LimiterConfig{Threshold: 1, Lookahead: 2, Release: 10}
	in := []float64{0.5, 0.5, 1.5, 0.5, 0.2, 0.3}

	l, err := NewLimiter[float64](cfg)
	if err != nil {
		t.Fatal(err)
	}
	var emitted []float64
	blocks := [][]float64{in[:3], in[3:]}
	for bi, blk := range blocks {
		wantLen := l.OutputLen(len(blk))
		dst := make([]float64, wantLen)
		n := l.Process(dst, blk)
		if n != wantLen {
			t.Fatalf("block %d: Process wrote %d but OutputLen said %d", bi, n, wantLen)
		}
		emitted = append(emitted, dst[:n]...)
	}
	wantTail := l.Retained()
	if wantTail != cfg.Lookahead {
		t.Fatalf("Retained = %d, want %d", wantTail, cfg.Lookahead)
	}
	tail := make([]float64, wantTail)
	tn := l.Flush(tail)
	if tn != wantTail {
		t.Fatalf("Flush wrote %d, want %d", tn, wantTail)
	}
	emitted = append(emitted, tail...)
	want := limiterWhole(t, cfg, in)
	if !slices.Equal(emitted, want) {
		t.Fatalf("blocked lifecycle output differs from whole:\n got %v\nwant %v", emitted, want)
	}

	mustPanicLimiter(t, "Process after Flush", func() {
		l.Process(make([]float64, 1), in[:1])
	})
	mustPanicLimiter(t, "double Flush", func() {
		l.Flush(make([]float64, 2))
	})

	l.Reset()
	if l.Retained() != 0 || l.Gain() != 1 {
		t.Fatalf("after Reset: retained=%d gain=%v, want 0/1", l.Retained(), l.Gain())
	}
	again := limiterWhole(t, cfg, in)
	if !slices.Equal(again, want) {
		t.Error("Reset did not restore the constructor state")
	}

	// Planar lifecycle errors.
	pl, err := NewLookaheadLimiter[float64](cfg)
	if err != nil {
		t.Fatal(err)
	}
	// First call with one channel succeeds (n=3, L=2 releases one frame).
	if n := pl.Process([][]float64{make([]float64, 3)}, [][]float64{{1, 2, 3}}); n != 1 {
		t.Fatalf("setup Process wrote %d, want 1", n)
	}
	mustPanicLimiter(t, "planar channel count change", func() {
		pl.Process([][]float64{make([]float64, 1), make([]float64, 1)}, [][]float64{{1}, {2}})
	})
	fresh := must(NewLookaheadLimiter[float64](cfg))
	mustPanicLimiter(t, "planar unequal planes", func() {
		fresh.Process([][]float64{make([]float64, 2), make([]float64, 1)}, [][]float64{{1, 2}, {3}})
	})
	short := must(NewLookaheadLimiter[float64](cfg))
	mustPanicLimiter(t, "planar short dst", func() {
		short.Process([][]float64{make([]float64, 0)}, [][]float64{{1, 2, 3, 4, 5}})
	})
}

// TestLimiterProcessorContract runs the package's generic Processor contract
// (exact OutputLen, block equivalence, Reset, short-dst panic, in-place) for
// the 1D mono facade at float64 and float32.
func TestLimiterProcessorContract(t *testing.T) {
	cfg := LimiterConfig{Threshold: 0.9, Lookahead: 4, Release: 20}
	ramp := rampAndTone(67)
	checkProcessor(t, func() Processor[float64, float64] {
		return must(NewLimiter[float64](cfg))
	}, ramp, -9999.0)

	real32 := make([]float32, len(ramp))
	for i, v := range ramp {
		real32[i] = float32(v)
	}
	checkProcessor(t, func() Processor[float32, float32] {
		return must(NewLimiter[float32](cfg))
	}, real32, float32(-9999))

	cplx := make([]complex128, len(ramp))
	for i, v := range ramp {
		cplx[i] = complex(v, ramp[(i*7+3)%len(ramp)])
	}
	checkProcessor(t, func() Processor[complex128, complex128] {
		return must(NewLimiter[complex128](cfg))
	}, cplx, complex(-9999, -9999))
}
