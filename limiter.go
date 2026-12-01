package dsp

import (
	"errors"
	"math"
)

// LimiterConfig sets a LookaheadLimiter's peak ceiling, its lookahead length
// and its gain-recovery time constant.
type LimiterConfig struct {
	// Threshold is the output peak ceiling as a linear amplitude. The limiter
	// keeps every finite output sample at or below it by lowering the gain; it
	// never hard-clips. A signal whose samples are all at or below Threshold
	// is passed at unity gain. Threshold must be positive and finite.
	Threshold float64
	// Lookahead is how many frames ahead the peak scan reaches. Output is
	// delayed by that many frames, which is the lead the gain uses to ramp
	// down before a peak is heard. Zero disables the pre-view: a peak is
	// reduced on its own frame, with no delay. Lookahead must not be negative.
	Lookahead int
	// Release is the gain recovery time constant, in samples. After a peak has
	// passed the gain returns toward 1 with the one-pole coefficient
	// 1-exp(-1/Release), so a small Release recovers quickly and a large one
	// holds the reduction. Release must be positive and finite.
	Release float64
}

func (c LimiterConfig) check() error {
	switch {
	case math.IsNaN(c.Threshold) || math.IsInf(c.Threshold, 0) || c.Threshold <= 0:
		return errors.New("dsp: limiter threshold must be positive and finite")
	case c.Lookahead < 0:
		return errors.New("dsp: limiter lookahead must be non-negative")
	case math.IsNaN(c.Release) || math.IsInf(c.Release, 0) || c.Release <= 0:
		return errors.New("dsp: limiter release must be positive and finite")
	}
	return nil
}

// gainCeiling returns the largest gain in (0, 1] that keeps a sample of
// finite, non-negative magnitude m at or below threshold. A sample no louder
// than the ceiling asks for unity gain.
func gainCeiling(threshold, m float64) float64 {
	if m <= threshold {
		return 1
	}
	return threshold / m
}

// releaseSnap is the remaining gain deficit at which the release is considered
// complete and the gain is set to exactly unity. It is far below any audible or
// numerical level (about 1e-11 dB), and it is what lets a long quiet tail
// come out bit-for-bit unchanged instead of settling one ulp below 1.
const releaseSnap = 1e-12

// roundingSafeThreshold lowers the requested ceiling by the headroom the
// gain arithmetic and the output conversion round through. For float64 and
// complex128 the gain is formed in float64 and the product rounds once, so
// eight ulps of the threshold cover both the ceiling division and the product
// rounding; for float32 and complex64 the result is rounded to the narrower
// width, where half an ulp is around 6e-8 relative, so a 1e-6 relative margin
// is used. The margin is acoustically negligible and makes the stored output
// bound unconditional rather than approximate.
func roundingSafeThreshold[T Sample](t float64) float64 {
	var z T
	switch any(&z).(type) {
	case *float32, *complex64:
		return t * (1 - 1e-6)
	default:
		s := t
		for range 8 {
			s = math.Nextafter(s, 0)
		}
		return s
	}
}

// gainRamp is the shared gain state of one limiter. The descent toward a
// lookahead-proven ceiling is a linear ramp timed to land on the window's
// loudest frame, so the gain moves smoothly before a peak; recovery after the
// peak is an exponential one-pole toward unity set by Release. The gain
// returned by advance is always at most own, the ceiling the current frame's
// own samples prove, which is the hard guarantee that rounding or a retargeted
// ramp can never push a sample past Threshold.
type gainRamp struct {
	g    float64 // gain applied to the previous frame; 1 before the first
	to   float64 // endpoint of the active descent
	step float64 // per-frame delta of the active descent (<= 0)
	left int     // descent steps still to apply
	relK float64 // release smoothing coefficient
}

func (r *gainRamp) reset() {
	r.g = 1
	r.to = 1
	r.step = 0
	r.left = 0
}

// advance returns the gain for the current frame. need is the gain the whole
// lookahead window requires (already capped at 1, and 0 for a non-finite
// peak); own is the hard ceiling for the current frame's channels; peakOff is
// the offset of the window's loudest frame from the current frame.
func (r *gainRamp) advance(need, own float64, peakOff int) float64 {
	if need < r.g {
		// Re-plan a linear descent from the current gain to need, landing on
		// the loudest frame after peakOff+1 steps. Re-planning on every frame
		// keeps the ramp straight as the sliding window approaches the peak:
		// the remaining step is the same one the previous plan had left.
		frames := peakOff + 1
		r.to = need
		r.step = (need - r.g) / float64(frames)
		r.left = frames
	}
	if r.left > 0 {
		r.g += r.step
		r.left--
		if r.left == 0 {
			r.g = r.to // land exactly on the planned ceiling
		}
	} else if r.g < 1 {
		r.g += r.relK * (1 - r.g)
		if r.g > 1 {
			r.g = 1
		}
		if 1-r.g <= releaseSnap {
			r.g = 1 // release complete: pass later frames through exactly
		}
	}
	// Hard per-frame safety backstop. The scheduled ramp stays under this
	// ceiling on its own for the quiet approach; the clamp is what makes the
	// bound unconditional for a frame that is itself a near-peak, for zero
	// lookahead and for non-finite input.
	if r.g > own {
		r.g = own
	}
	if r.g > 1 {
		r.g = 1
	}
	if r.g < 0 || math.IsNaN(r.g) || math.IsInf(r.g, 0) {
		r.g = own
	}
	return r.g
}

// LookaheadLimiter limits a stream of planar PCM channels: one slice per
// channel, all planes the same length, mono being a single plane. Every
// channel shares one gain at each frame, computed from the loudest sample
// across all channels and the Lookahead frames ahead, so stereo balance is
// preserved and the loudest channel never crosses Threshold. Interleaved
// audio reaches it through Deinterleave and returns through Interleave.
//
// The output is delayed by Lookahead frames: Process emits only frames whose
// full lookahead window is known and keeps the rest, which later Process
// calls or Flush release. Because each frame's gain is a pure state-machine
// step over frames in order, the output after one Process plus Flush is
// bit-identical to any split into blocks, whatever the block lengths.
//
// Non-finite samples (NaN or +/-Inf) are treated as unbounded peaks: they
// drive the shared gain toward zero and the non-finite samples themselves
// are written as silence, so the output stays finite and bounded instead of
// propagating NaN or Inf. A legal config is validated by the constructor;
// changing the channel count or plane lengths between calls panics, as the
// other block processors' dst/src contracts do. Not safe for concurrent use.
type LookaheadLimiter[T Sample] struct {
	cfg  LimiterConfig
	safe float64 // Threshold with rounding headroom, used as the gain ceiling
	gc   gainRamp
	buf  [][]T // ingested frames not yet emitted, one plane per channel
	done bool  // Flush has drained the stream
}

// NewLookaheadLimiter returns a LookaheadLimiter for cfg. The sample type
// cannot be inferred and has to be given, as in
// NewLookaheadLimiter[float64](LimiterConfig{Threshold: 1, Lookahead: 2, Release: 20}).
func NewLookaheadLimiter[T Sample](cfg LimiterConfig) (*LookaheadLimiter[T], error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	l := &LookaheadLimiter[T]{cfg: cfg, safe: roundingSafeThreshold[T](cfg.Threshold)}
	l.gc.relK = 1 - math.Exp(-1/cfg.Release)
	l.Reset()
	return l, nil
}

// Config returns the settings in use.
func (l *LookaheadLimiter[T]) Config() LimiterConfig { return l.cfg }

// Gain returns the shared gain applied to the last emitted frame. It is 1
// before the first frame is emitted and returns toward 1 during release.
func (l *LookaheadLimiter[T]) Gain() float64 { return l.gc.g }

// Retained returns the frames per channel still held back, which Flush writes.
func (l *LookaheadLimiter[T]) Retained() int {
	if len(l.buf) == 0 {
		return 0
	}
	return len(l.buf[0])
}

// OutputLen returns how many frames Process will write for that many new
// input frames given the state carried from earlier calls. It is exact: dst
// planes must have room for it.
func (l *LookaheadLimiter[T]) OutputLen(inputs int) int {
	return max(0, l.Retained()+inputs-l.cfg.Lookahead)
}

// Process appends the src planes and emits every frame whose lookahead window
// is complete. It writes the emitted frames to the corresponding dst planes
// starting at index 0 and returns their count, which is OutputLen(len(src[0]))
// while the stream is active. It panics if dst has fewer planes than src or a
// plane shorter than the count written, if the src planes differ in length,
// if the channel count changes, or if called after Flush; Reset starts a new
// stream. dst planes may share memory with src planes: src is copied into the
// internal buffer before any output is written.
func (l *LookaheadLimiter[T]) Process(dst, src [][]T) int {
	if l.done {
		panic("dsp: LookaheadLimiter.Process after Flush; Reset to start another stream")
	}
	if len(src) == 0 {
		panic("dsp: LookaheadLimiter.Process needs at least one channel")
	}
	n := len(src[0])
	for _, p := range src {
		if len(p) != n {
			panic("dsp: LookaheadLimiter.Process src planes must have equal length")
		}
	}
	if l.buf == nil {
		l.buf = make([][]T, len(src))
	} else if len(l.buf) != len(src) {
		panic("dsp: LookaheadLimiter.Process channel count changed")
	}
	if len(dst) != len(src) {
		panic("dsp: LookaheadLimiter.Process dst must have one plane per src channel")
	}
	for c := range src {
		l.buf[c] = append(l.buf[c], src[c]...)
	}
	return l.emit(dst, false)
}

// Flush writes every frame still held back, judging the tail with the window
// that exists (missing future frames count as silence). It returns the number
// of frames written per channel; dst planes must be at least Retained() long.
// Flush ends the stream: a later Process or Flush panics until Reset.
func (l *LookaheadLimiter[T]) Flush(dst [][]T) int {
	if l.done {
		panic("dsp: LookaheadLimiter.Flush called twice; Reset to start another stream")
	}
	l.done = true
	return l.emit(dst, true)
}

// Reset drops every buffered frame and returns the gain to unity, so the
// limiter starts a new stream exactly as its constructor left it.
func (l *LookaheadLimiter[T]) Reset() {
	l.buf = nil
	l.done = false
	l.gc.reset()
}

// emit runs the gain state machine over the frames ready to release and writes
// them to dst. With flush false it releases all but the last Lookahead frames,
// whose windows still need future input; with flush true it releases all
// retained frames with truncated windows.
func (l *LookaheadLimiter[T]) emit(dst [][]T, flush bool) int {
	if len(l.buf) == 0 {
		return 0
	}
	total := len(l.buf[0])
	emitN := total - l.cfg.Lookahead
	if flush {
		emitN = total
	}
	if emitN < 0 {
		emitN = 0
	}
	if emitN == 0 {
		return 0
	}
	if len(dst) != len(l.buf) {
		panic("dsp: LookaheadLimiter emit dst must have one plane per channel")
	}
	for c := range l.buf {
		checkDst("LookaheadLimiter", len(dst[c]), emitN)
	}
	L := l.cfg.Lookahead
	for k := range emitN {
		// The window is frames [k, end) of the retained buffer. During Process
		// it always spans L+1 frames for the released prefix; on Flush it is
		// truncated at the end of the stream.
		end := total
		if L < total-k {
			end = k + L + 1
		}
		mWin, mOwn := 0.0, 0.0
		peakOff := 0
		windowBad, ownBad := false, false
		for j := k; j < end; j++ {
			var mj float64
			frameBad := false
			for c := range l.buf {
				mc := magnitude(l.buf[c][j])
				if math.IsNaN(mc) || math.IsInf(mc, 0) {
					frameBad = true
					continue
				}
				if mc > mj {
					mj = mc
				}
			}
			if j == k {
				mOwn = mj
				ownBad = frameBad
			}
			switch {
			case frameBad:
				if !windowBad {
					peakOff = j - k
				}
				windowBad = true
				mWin = math.Inf(1)
			case mj > mWin:
				mWin = mj
				peakOff = j - k
			}
		}

		var need float64
		if windowBad {
			need = 0
		} else {
			need = gainCeiling(l.safe, mWin)
		}
		own := 0.0
		if !ownBad {
			own = gainCeiling(l.safe, mOwn)
		}
		g := l.gc.advance(need, own, peakOff)

		for c := range l.buf {
			x := l.buf[c][k]
			m := magnitude(x)
			if math.IsNaN(m) || math.IsInf(m, 0) {
				var zero T
				dst[c][k] = zero // non-finite sample: bounded silence
				continue
			}
			y := scaleSample(x, g)
			// Final numerical ceiling guard. The gain state already targets the
			// rounding-safe l.safe, so this never fires in the normal range; it
			// only removes the residual that float rounding (or the coarse
			// precision of a subnormal gain under an extreme threshold) can
			// leave above Threshold. It is a multiplicative correction, not
			// clipping: the sample is scaled a little further, never flattened
			// to the ceiling.
			if my := magnitude(y); math.IsInf(my, 0) {
				var zero T
				dst[c][k] = zero
			} else if my > l.cfg.Threshold {
				dst[c][k] = scaleSample(y, l.safe/my)
			} else {
				dst[c][k] = y
			}
		}
	}
	// Drop the released prefix; the remaining suffix is the lookahead tail.
	for c := range l.buf {
		l.buf[c] = append(l.buf[c][:0], l.buf[c][emitN:]...)
	}
	return emitN
}

// Limit limits every plane of src in one call and writes the complete result
// to dst, including the Lookahead tail a streaming Process leaves for Flush.
// It returns the number of frames per channel, len(src[0]). dst must have one
// plane per src channel and each plane at least len(src[0]) samples. The
// result equals running NewLookaheadLimiter and one Process followed by
// Flush; use LookaheadLimiter directly to feed a stream in blocks.
func Limit[T Sample](dst, src [][]T, cfg LimiterConfig) (int, error) {
	l, err := NewLookaheadLimiter[T](cfg)
	if err != nil {
		return 0, err
	}
	if len(src) == 0 {
		return 0, errors.New("dsp: Limit needs at least one channel")
	}
	n := len(src[0])
	if len(dst) != len(src) {
		return 0, errors.New("dsp: Limit dst must have one plane per src channel")
	}
	for c := range src {
		if len(src[c]) != n {
			return 0, errors.New("dsp: Limit src planes must have equal length")
		}
		if len(dst[c]) < n {
			return 0, errors.New("dsp: Limit dst planes must hold all frames")
		}
	}
	emitted := l.Process(dst, src)
	tailDst := make([][]T, len(dst))
	for c := range dst {
		tailDst[c] = dst[c][emitted:]
	}
	l.Flush(tailDst)
	return n, nil
}

// Limiter is the one-stream lookahead limiter: the 1D facade over
// LookaheadLimiter that implements Processor[T, T], so it joins the same
// block contract as AGC and FIRFilter. Process writes OutputLen(len(src))
// samples and keeps the Lookahead tail; call Flush with a slice of
// Retained() length at end of stream to release it. It applies one gain to
// the single stream. For several channels that must share one gain, use
// LookaheadLimiter with one plane per channel; Deinterleave and Interleave
// bridge an interleaved buffer to that planar layout. Not safe for concurrent
// use.
type Limiter[T Sample] struct {
	p *LookaheadLimiter[T]
}

// NewLimiter returns a mono lookahead limiter for cfg. The sample type has to
// be given, as in NewLimiter[float64](LimiterConfig{Threshold: 1, Lookahead: 2, Release: 20}).
func NewLimiter[T Sample](cfg LimiterConfig) (*Limiter[T], error) {
	p, err := NewLookaheadLimiter[T](cfg)
	if err != nil {
		return nil, err
	}
	return &Limiter[T]{p: p}, nil
}

// Config returns the settings in use.
func (l *Limiter[T]) Config() LimiterConfig { return l.p.Config() }

// Gain returns the shared gain applied to the last emitted sample.
func (l *Limiter[T]) Gain() float64 { return l.p.Gain() }

// Retained returns the samples still held back, which Flush writes.
func (l *Limiter[T]) Retained() int { return l.p.Retained() }

// OutputLen returns how many samples Process will write for that many inputs
// given the carried delay state.
func (l *Limiter[T]) OutputLen(inputs int) int { return l.p.OutputLen(inputs) }

// Process writes the limited, delayed prefix to dst and returns
// OutputLen(len(src)). It panics if dst is shorter, if called after Flush,
// or on the other contract violations LookaheadLimiter documents. dst may be
// the same slice as src.
func (l *Limiter[T]) Process(dst, src []T) int {
	return l.p.Process([][]T{dst}, [][]T{src})
}

// Flush writes the held tail to dst, which must be at least Retained() long,
// and ends the stream until Reset.
func (l *Limiter[T]) Flush(dst []T) int {
	return l.p.Flush([][]T{dst})
}

// Reset returns the limiter to its constructor state for a new stream.
func (l *Limiter[T]) Reset() { l.p.Reset() }
