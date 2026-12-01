package dsp

import (
	"errors"
	"math"
	"sort"
)

// ClickInterval is a run of consecutive frames flagged as a short anomalous
// event such as a vinyl tick or a digital pop. The interval is half-open:
// frames Start through End-1. Indices are frame positions in the stream, the
// same on every channel, and are absolute across the calls of a Declicker.
//
// Repaired says whether the interval was replaced by interpolation. When it
// is false the samples were left exactly as they came in: the run was longer
// than MaxRun, reached the signal's edge without two finite anchors, looked
// like a real step or drum hit rather than a click, or could not produce
// finite replacement values.
type ClickInterval struct {
	Start, End int
	Repaired   bool
}

// DeclickConfig sets how clicks are detected and repaired.
type DeclickConfig struct {
	// Threshold is how far a sample must stand out from the straight line
	// between its neighbors, in units of the robust local step size (the
	// median absolute one-sample step within Context frames). About 6 suits
	// ordinary recordings: larger trusts the signal more.
	Threshold float64
	// MaxRun is the longest flagged run, in frames, that may be interpolated
	// over. A longer run is reported but never modified, since a long burst
	// cannot be told apart from lost material.
	MaxRun int
	// Context is how many frames on either side of a frame feed its scale
	// estimate and anchor search. It is also the lookahead a Declicker holds
	// back, so its repair latency is Context frames per channel.
	Context int
	// Floor is an absolute residual, in full-scale units, below which nothing
	// is ever a click. It keeps a spike in digital silence detectable when the
	// local scale is zero and keeps rounding-sized residuals in near-silence
	// from being flagged.
	Floor float64
}

// DefaultDeclickConfig returns the settings used when none are given: a
// six-sigma threshold against the local step scale, runs of at most four
// frames, sixteen frames of context and a floor a millionth of full scale.
func DefaultDeclickConfig() DeclickConfig {
	return DeclickConfig{Threshold: 6, MaxRun: 4, Context: 16, Floor: 1e-6}
}

func (c DeclickConfig) check() error {
	switch {
	case !(c.Threshold > 0) || math.IsInf(c.Threshold, 0) || math.IsNaN(c.Threshold):
		return errors.New("dsp: declick threshold must be positive and finite")
	case c.MaxRun < 1:
		return errors.New("dsp: declick maximum run must be at least one frame")
	case c.Context < 1:
		return errors.New("dsp: declick context must be at least one frame")
	case c.Floor < 0 || math.IsInf(c.Floor, 0) || math.IsNaN(c.Floor):
		return errors.New("dsp: declick floor must be finite and not negative")
	}
	return nil
}

// Declick detects and repairs short clicks in planar PCM: one plane per
// channel, all planes the same length, mono being a single plane. It returns
// every flagged interval with its frame indices and whether it was repaired.
//
// Only frames inside a repaired interval are modified; everything else is
// copied from src unchanged, including samples in intervals reported as not
// repaired. A click found on any channel flags the same frame range on every
// channel, but a channel whose own samples fit the interval is left untouched,
// so the channel timing stays aligned without fabricating changes. It panics
// if dst has fewer channels or shorter planes than src.
func Declick[T Float](dst, src [][]T, cfg DeclickConfig) ([]ClickInterval, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	if len(src) == 0 {
		return nil, errors.New("dsp: Declick needs at least one channel")
	}
	n := len(src[0])
	if len(dst) != len(src) {
		panic("dsp: Declick dst must have one plane per src channel")
	}
	for c := range src {
		if len(src[c]) != n {
			return nil, errors.New("dsp: Declick src planes must have equal length")
		}
		checkDst("Declick", len(dst[c]), n)
	}
	for c := range src {
		copy(dst[c][:n], src[c])
	}
	work := make([][]float64, len(src))
	for c := range src {
		work[c] = toFloat64Plane(dst[c][:n])
	}
	events, _ := declickCore(work, 0, n, cfg, nil, nil)
	// Only repaired ranges ever differ from src, and a float32 value makes the
	// float64 round trip exactly even where a clean channel is rewritten.
	for _, ev := range events {
		if !ev.Repaired {
			continue
		}
		for c := range work {
			fromFloat64Plane(dst[c][ev.Start:ev.End], work[c][ev.Start:ev.End])
		}
	}
	return events, nil
}

// Declicker repairs a stream a block at a time with the same decisions
// Declick makes on the whole recording. It holds Context frames of lookahead
// plus the same amount of original history, so a frame is judged with its full
// neighborhood however the input is split into blocks, and a click straddling
// a block boundary is handled in one piece. Detection always reads original
// samples; repaired values exist only in the output. Not safe for concurrent
// use.
type Declicker[T Float] struct {
	cfg DeclickConfig
	// raw holds unmodified input frames. raw[0] is absolute frame base, and
	// frames before start are retained history that earlier calls already
	// emitted.
	raw   [][]T
	base  int
	start int
	// events accumulates intervals in absolute frame indices until Events.
	events []ClickInterval
}

// NewDeclicker returns a streaming declicker for cfg. The sample type cannot
// be inferred and has to be given, as in NewDeclicker[float32](cfg).
func NewDeclicker[T Float](cfg DeclickConfig) (*Declicker[T], error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	return &Declicker[T]{cfg: cfg}, nil
}

// Config returns the settings in use.
func (d *Declicker[T]) Config() DeclickConfig { return d.cfg }

// OutputLen is an upper bound on the frames a call with inputs new frames can
// write: the new frames plus the ones already retained ahead of the
// Context-frame lookahead. Process returns the smaller number it wrote.
func (d *Declicker[T]) OutputLen(inputs int) int {
	if len(d.raw) == 0 {
		return inputs
	}
	retained := len(d.raw[0]) - d.start
	return max(0, retained+inputs-d.cfg.Context)
}

// Process appends src, repairs every frame whose full Context-frame
// neighborhood is now known, writes those frames to dst and returns how many
// it wrote. Frames held back come out of later calls or Flush. It panics if
// dst has fewer channels or shorter planes than the number written, or if the
// channel count or src plane lengths change between calls. dst may be src.
func (d *Declicker[T]) Process(dst, src [][]T) int {
	if len(src) == 0 {
		panic("dsp: Declicker.Process needs at least one channel")
	}
	n := len(src[0])
	for _, p := range src {
		if len(p) != n {
			panic("dsp: Declicker.Process src planes must have equal length")
		}
	}
	if d.raw == nil {
		d.raw = make([][]T, len(src))
	} else if len(d.raw) != len(src) {
		panic("dsp: Declicker.Process channel count changed")
	}
	for c := range src {
		d.raw[c] = append(d.raw[c], src[c]...)
	}
	return d.emit(dst, false)
}

// Flush writes every frame still held back, judging the signal's tail with
// the neighborhood that exists rather than waiting for more lookahead, and
// returns the number written. Retained returns how many frames that is, so
// dst can be sized before the call. After it returns the Declicker is empty
// but keeps its absolute frame position; Reset restarts the stream.
func (d *Declicker[T]) Flush(dst [][]T) int {
	if len(d.raw) == 0 {
		return 0
	}
	return d.emit(dst, true)
}

// Retained returns the frames not yet emitted, which Flush writes all of.
func (d *Declicker[T]) Retained() int {
	if len(d.raw) == 0 {
		return 0
	}
	return len(d.raw[0]) - d.start
}

// Events returns the flagged intervals recorded since the previous call to
// Events, indexed by absolute frame position in the stream, and clears the
// record. Intervals repaired and intervals left alone are both included.
func (d *Declicker[T]) Events() []ClickInterval {
	events := d.events
	d.events = nil
	return events
}

// Reset restarts the declicker at frame zero with no retained history.
func (d *Declicker[T]) Reset() {
	d.raw = nil
	d.base, d.start = 0, 0
	d.events = nil
}

// emit runs the core over the retained frames, copies finalized output to dst
// and trims the retained buffer, keeping up to Context frames of history. On
// flush all retained frames are finalized.
func (d *Declicker[T]) emit(dst [][]T, flush bool) int {
	total := len(d.raw[0])
	limit := total - d.cfg.Context
	if flush {
		limit = total
	}
	if d.start >= limit {
		return 0
	}
	if len(dst) != len(d.raw) {
		panic("dsp: Declicker dst must have one plane per channel")
	}
	work := make([][]float64, len(d.raw))
	for c, p := range d.raw {
		work[c] = toFloat64Plane(p)
	}
	scratchA, scratchB := make([]float64, 0, 2*d.cfg.Context+1), make([]float64, 0, 2*d.cfg.Context+1)
	events, safe := declickCore(work, d.start, limit, d.cfg, scratchA, scratchB)
	for _, ev := range events {
		ev.Start += d.base
		ev.End += d.base
		d.events = append(d.events, ev)
	}
	written := safe - d.start
	for c := range dst {
		checkDst("Declicker", len(dst[c]), written)
		fromFloat64Plane(dst[c][:written], work[c][d.start:safe])
	}
	// Keep at most Context original frames before the emitted boundary, so the
	// next call's backward windows see exactly what a whole-signal pass sees.
	drop := max(0, safe-d.cfg.Context)
	for c := range d.raw {
		d.raw[c] = append(d.raw[c][:0], d.raw[c][drop:]...)
	}
	d.base += drop
	d.start = safe - drop
	return written
}

// declickCore flags and repairs clicks in work over frames [start, limit),
// reading context anywhere in the planes but never modifying a frame at or
// past limit. It returns the finalized intervals (local indices) and safe, the
// first frame not finalized in this pass: a run touching limit when more
// frames follow is deferred, so a click can never be judged without its full
// extent. scratchA and scratchB, if non-nil, are reused for scale estimates.
func declickCore(work [][]float64, start, limit int, cfg DeclickConfig, scratchA, scratchB []float64) ([]ClickInterval, int) {
	channels := len(work)
	flagged := make([][]bool, channels)
	union := make([]bool, limit)
	for c, x := range work {
		f := make([]bool, limit)
		flagged[c] = f
		for i := start; i < limit; i++ {
			v := x[i]
			if !isFinite(v) {
				f[i] = true
				union[i] = true
				continue
			}
			// The edge of the available material has no neighbor on one side,
			// so a finite edge sample cannot be predicted two-sidedly.
			if i == 0 || i == len(x)-1 {
				continue
			}
			a, b := x[i-1], x[i+1]
			if !isFinite(a) || !isFinite(b) {
				continue
			}
			scale, ok := localStepScale(x, i, cfg.Context, scratchA, scratchB)
			if !ok {
				continue
			}
			threshold := max(cfg.Floor, cfg.Threshold*scale)
			// Two-sided linear prediction: a true step edge lies exactly on
			// the line between its neighbors, so only a frame that departs
			// from the local trend is flagged. A spike also disturbs its
			// neighbors' prediction, so they get flagged too; repairRun trims
			// those frames back off once it sees the anchor line.
			if math.Abs(v-(a+b)*0.5) > threshold {
				f[i] = true
				union[i] = true
			}
		}
	}
	var events []ClickInterval
	safe := limit
	for i := start; i < limit; {
		if !union[i] {
			i++
			continue
		}
		s := i
		for i < limit && union[i] {
			i++
		}
		e := i
		// A run ending at limit might continue into frames not judged yet.
		// Defer it and everything behind its start to a later pass.
		if e == limit && limit < len(work[0]) {
			safe = s
			break
		}
		events = append(events, repairRun(work, flagged, s, e, cfg, scratchA, scratchB))
	}
	return events, safe
}

// repairRun handles one contiguous union run [s, e). On every channel that
// flagged a frame in it, it finds finite anchors on both sides, checks that
// the jump between them is plausible for the local step scale (a real step or
// drum attack fails this and is preserved), then trims the run back to the
// frames that actually depart from the anchor line — a spike's neighbors only
// looked wrong because they predicted through it. The trimmed span must stay
// within MaxRun and contain a real departure. No channel is modified unless
// every affected channel qualifies, so a run any channel cannot repair is
// reported unrepaired with all its samples left in place. The returned
// interval spans the union of the trimmed ranges, or the original run when it
// could not be repaired.
func repairRun(work [][]float64, flagged [][]bool, s, e int, cfg DeclickConfig, scratchA, scratchB []float64) ClickInterval {
	type plan struct{ left, right, lo, hi int }
	plans := make([]plan, len(work))
	repairable := false
	for c := range plans {
		plans[c] = plan{left: -1, right: -1, lo: s, hi: e}
	}
	for c, x := range work {
		needed := false
		for i := s; i < e; i++ {
			if flagged[c][i] {
				needed = true
				break
			}
		}
		if !needed {
			continue
		}
		left := s - 1
		for left >= 0 && !isFinite(x[left]) {
			left--
		}
		right := e
		for right < len(x) && !isFinite(x[right]) {
			right++
		}
		if left < 0 || right >= len(x) {
			return ClickInterval{Start: s, End: e}
		}
		scale, _ := localStepScale(x, s, cfg.Context, scratchA, scratchB)
		gap := float64(right - left)
		// Independent normal steps add in power, so the allowed anchor jump
		// grows with the square root of the distance it spans.
		stepThreshold := max(cfg.Floor, cfg.Threshold*scale*math.Sqrt(gap))
		if math.Abs(x[right]-x[left]) > stepThreshold {
			return ClickInterval{Start: s, End: e}
		}
		lineAt := func(i int) float64 {
			return x[left] + (x[right]-x[left])*float64(i-left)/gap
		}
		// Trim frames that fit the anchor line: the neighbors a spike made
		// look suspicious, and any clean frame the union pulled in.
		lo, hi := s, e
		threshold := max(cfg.Floor, cfg.Threshold*scale)
		for lo < hi {
			p := lineAt(lo)
			v := x[lo]
			if isFinite(p) && (isFinite(v) && math.Abs(v-p) <= threshold) {
				lo++
				continue
			}
			break
		}
		for hi > lo {
			i := hi - 1
			p := lineAt(i)
			v := x[i]
			if isFinite(p) && (isFinite(v) && math.Abs(v-p) <= threshold) {
				hi--
				continue
			}
			break
		}
		if lo >= hi || hi-lo > cfg.MaxRun {
			return ClickInterval{Start: s, End: e}
		}
		plans[c] = plan{left, right, lo, hi}
		repairable = true
	}
	if !repairable {
		// Every channel's flagged frames fit the local trend: not a click.
		return ClickInterval{Start: s, End: e}
	}
	spanLo, spanHi := e, s
	for _, pr := range plans {
		if pr.left < 0 {
			continue
		}
		spanLo = min(spanLo, pr.lo)
		spanHi = max(spanHi, pr.hi)
	}
	for c, pr := range plans {
		if pr.left < 0 {
			continue
		}
		x := work[c]
		gap := float64(pr.right - pr.left)
		for i := pr.lo; i < pr.hi; i++ {
			p := x[pr.left] + (x[pr.right]-x[pr.left])*float64(i-pr.left)/gap
			if !isFinite(p) {
				return ClickInterval{Start: s, End: e}
			}
			x[i] = p
		}
	}
	return ClickInterval{Start: spanLo, End: spanHi, Repaired: true}
}

// localStepScale returns the typical one-sample step size near i: the median
// absolute finite step in the Context-frame window. The median is robust to a
// short click because its contaminated steps are a minority of the window,
// which a mean or an MAD-of-steps estimate would inherit and inflate until a
// real click no longer stood out. Steps touching a non-finite sample are
// dropped, and ok is false when fewer than three steps remain.
func localStepScale(x []float64, i, context int, scratchA, scratchB []float64) (scale float64, ok bool) {
	lo := max(0, i-context)
	hi := min(len(x)-1, i+context)
	steps := scratchA[:0]
	for k := lo; k < hi; k++ {
		a, b := x[k], x[k+1]
		if isFinite(a) && isFinite(b) {
			steps = append(steps, math.Abs(b-a))
		}
	}
	if len(steps) < 3 {
		return 0, false
	}
	return medianOf(scratchB[:0], steps), true
}

// medianOf returns the median of a copy of values, leaving values untouched.
// scratch is used as the copy's backing array when it has room. Only finite
// steps reach the scale estimate, so no NaN ordering is at stake.
func medianOf(scratch, values []float64) float64 {
	sorted := append(scratch[:0], values...)
	sort.Float64s(sorted)
	n := len(sorted)
	if n&1 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) * 0.5
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// toFloat64Plane returns the plane's samples as float64. The copy keeps the
// source pristine and lets every width share one float64 algorithm.
func toFloat64Plane[T Float](src []T) []float64 {
	out := make([]float64, len(src))
	switch s := any(src).(type) {
	case []float64:
		copy(out, s)
	case []float32:
		for i, v := range s {
			out[i] = float64(v)
		}
	default:
		panic("dsp: declick: unsupported sample width")
	}
	return out
}

// fromFloat64Plane writes the float64 plane into dst at its own width.
func fromFloat64Plane[T Float](dst []T, src []float64) {
	switch d := any(dst).(type) {
	case []float64:
		copy(d, src)
	case []float32:
		for i, v := range src {
			d[i] = float32(v)
		}
	default:
		panic("dsp: declick: unsupported sample width")
	}
}
