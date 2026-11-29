package analysis

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"samuelks.com/dsp"
)

// Onset is one struck moment found in a stream: the sample the rise is
// reported at, quantized to a frame start, and the spectral flux that crossed
// the threshold there.
//
// Strength is a sum of positive bin-magnitude changes on the same normalized
// scale as a spectrogram's levels, so two onsets compare in proportion but the
// number has no absolute unit.
type Onset struct {
	Sample   int64
	Time     float64
	Strength float64
}

// OnsetOptions tunes an onset detector. The framing fields live in the embedded
// STFTOptions; only Size, Hop and Window are read, and a two-sided (Complex)
// framing is rejected, since onset detection runs on a real signal.
type OnsetOptions struct {
	STFTOptions

	// Threshold is how far a frame's spectral flux must rise above the local
	// mean of earlier frames to start an event, as a multiplier of that mean.
	// Zero selects 1.5. One would mean "at the average", which noise alone
	// crosses about half the time.
	Threshold float64

	// HistorySec is how far back the local mean reaches. Zero selects 250 ms,
	// long enough to hold several frames of the playing before a hit and short
	// enough to follow a changing level.
	HistorySec float64

	// MinIntervalSec is the shortest time between reported events. While one is
	// in force only the strongest frame of a run survives, so a held note's
	// continued energy is not reported again and a flam comes out as one hit.
	// Zero selects 50 ms.
	MinIntervalSec float64

	// BandLo and BandHi restrict the flux to a frequency band in Hz. Both zero
	// uses every bin. A drum track's transient energy sits in the low bins, and
	// narrowing the band keeps a bright cymbal elsewhere from deciding.
	BandLo, BandHi float64

	// Floor is the smallest spectral flux, on the normalized magnitude scale,
	// that can count as an onset. The adaptive threshold alone cannot reject
	// near-silence: where the local mean is effectively zero, any floating-point
	// frame-to-frame ripple divides out as a large relative change. Zero selects
	// 1e-9, about 180 dB below full scale, enough to discard rounding dust while
	// passing anything audible.
	Floor float64
}

// OnsetTrack is the result of an onset detector: every event in stream order
// and the framing they were found with.
type OnsetTrack struct {
	Rate       float64
	Size       int
	Hop        int
	Events     []Onset
	Threshold  float64
	HistorySec float64
}

// OnsetBuilder finds note onsets from spectral flux on a signal fed a piece at
// a time. Each frame is transformed on arrival and compared with the frame
// before it, so nothing proportional to the input length is held and a capture
// larger than memory can be scanned a block at a time. It is not safe for
// concurrent use.
//
// The decision is causal, local and one frame late. A frame's flux is the sum
// of its bins' positive magnitude changes over the previous frame. An event is
// a local peak of flux -- at least as strong as the frame before it and
// stronger than the frame after it -- that also exceeds Threshold times the
// mean flux over the preceding HistorySec. The peak condition is what keeps a
// held note from retriggering: once the note is sounding its flux falls back to
// a small frame-to-frame ripple, which never forms a peak even where it crosses
// the adaptive mean. During an event, and for MinIntervalSec after it, a
// stronger qualifying peak replaces the pending one rather than starting
// another, so a flam comes out as one hit. The same samples in any number of
// Write calls produce the same events.
type OnsetBuilder struct {
	rate      float64
	opt       OnsetOptions
	size      int
	hop       int
	threshold float64
	floor     float64
	minGap    int64

	w      []float64
	gain   float64
	fft    *dsp.FFT[complex128]
	spec   []complex128
	rbuf   []float64
	mag    []float64 // current frame's normalized magnitudes, one-sided bins
	prev   []float64 // previous frame's normalized magnitudes, one-sided bins
	lo, hi int       // bin range the flux is summed over

	ring []float64
	have int
	drop int64

	start int64 // index of the next frame's first sample
	total int64

	hist     []float64 // ring of past flux values for the local mean
	histHead int
	histN    int

	// The frame awaiting the one-frame look-ahead that proves it is a peak. Its
	// decision runs when the next frame arrives, or at Close for the last frame.
	pend        Onset
	pendFlux    float64
	prevFlux    float64 // flux of the frame before the pending one
	havePending bool

	candidate  Onset
	haveCand   bool
	candExpiry int64 // earliest sample at which the candidate may be reported
	events     []Onset
	err        error
}

// NewOnsetBuilder starts an onset detector.
func NewOnsetBuilder(rate float64, opt OnsetOptions) (*OnsetBuilder, error) {
	if rate <= 0 {
		return nil, fmt.Errorf("analysis: a sample rate of %g", rate)
	}
	if opt.Complex {
		return nil, errors.New("analysis: onset detection runs on a real signal; a two-sided framing is not supported")
	}
	if opt.Size == 1 {
		return nil, fmt.Errorf("analysis: a frame size of %d; two is the smallest transform with a frequency axis", opt.Size)
	}
	size := roundPow2(opt.Size, 2048)
	hop := opt.Hop
	if hop <= 0 {
		hop = size / 4
	}
	if hop <= 0 {
		hop = 1
	}
	threshold := opt.Threshold
	if threshold <= 0 {
		threshold = 1.5
	}
	floor := opt.Floor
	if floor <= 0 {
		floor = 1e-9
	}
	histSec := opt.HistorySec
	if histSec <= 0 {
		histSec = 0.25
	}
	histFrames := int(math.Round(histSec * rate / float64(hop)))
	histFrames = max(1, histFrames)

	minGap := int64(0)
	if opt.MinIntervalSec > 0 {
		minGap = max(1, int64(math.Round(opt.MinIntervalSec*rate)))
	}

	bins := size/2 + 1
	lo, hi := 0, bins
	if opt.BandLo != 0 || opt.BandHi != 0 {
		if opt.BandLo < 0 || opt.BandHi < 0 || (opt.BandHi > 0 && opt.BandHi <= opt.BandLo) {
			return nil, fmt.Errorf("analysis: an onset band of [%g, %g] Hz is empty or reversed", opt.BandLo, opt.BandHi)
		}
		lo = int(opt.BandLo * float64(size) / rate)
		lo = max(0, min(lo, bins))
		hi = bins
		if opt.BandHi > 0 {
			// Bin k holds k*rate/size, so the first bin above BandHi ends the range.
			hi = int(opt.BandHi*float64(size)/rate) + 1
			hi = max(lo, min(hi, bins))
		}
		if lo >= hi {
			return nil, fmt.Errorf("analysis: the onset band [%g, %g] Hz contains no %d point frame bin at %g Hz", opt.BandLo, opt.BandHi, size, rate)
		}
	}

	b := &OnsetBuilder{
		rate: rate, opt: opt, size: size, hop: hop,
		threshold: threshold, floor: floor, minGap: minGap,
		hist: make([]float64, histFrames),
		lo:   lo, hi: hi,
	}
	b.w = make([]float64, size)
	if opt.Window != nil {
		opt.Window(b.w)
	} else {
		dsp.KaiserWindow(b.w, analysisBeta)
	}
	b.gain, _ = dsp.WindowGain(b.w)
	if b.gain <= 0 {
		return nil, errors.New("analysis: the onset window has zero gain and passes nothing")
	}

	f, err := dsp.NewFFT[complex128](size)
	if err != nil {
		return nil, err
	}
	b.fft = f
	b.spec = make([]complex128, size)
	b.rbuf = make([]float64, size)
	b.mag = make([]float64, bins)
	b.prev = make([]float64, bins)
	b.ring = make([]float64, size)
	return b, nil
}

// Reset clears the accumulated frames and events, so the builder starts a new
// signal.
func (b *OnsetBuilder) Reset() {
	// The options were validated when this builder was made.
	n, err := NewOnsetBuilder(b.rate, b.opt)
	if err != nil {
		return
	}
	*b = *n
}

// Write adds samples.
func (b *OnsetBuilder) Write(x []float64) error {
	if b.err != nil {
		return b.err
	}
	b.total += int64(len(x))
	for len(x) > 0 {
		if b.drop > 0 {
			n := min(b.drop, int64(len(x)))
			x = x[n:]
			b.drop -= n
			continue
		}
		n := copy(b.ring[b.have:b.size], x)
		b.have += n
		x = x[n:]
		if b.have < b.size {
			return nil
		}
		b.processFrame()
		b.advance()
	}
	return nil
}

// advance slides the ring on by one hop, which for a hop wider than the frame
// means dropping samples that no frame covers.
func (b *OnsetBuilder) advance() {
	b.start += int64(b.hop)
	if b.hop < b.have {
		copy(b.ring, b.ring[b.hop:b.have])
		b.have -= b.hop
		return
	}
	b.drop = int64(b.hop - b.have)
	b.have = 0
}

// processFrame transforms the frame in the ring into its spectral flux and
// hands it to the event state machine.
//
// The magnitude scaling is the spectrogram's: window, transform, magnitude
// divided by the window's coherent gain with the factor of two that the mirror
// bin holds, DC and Nyquist halved because they have no mirror. The flux is
// therefore comparable to a spectrogram's levels even though it is linear.
func (b *OnsetBuilder) processFrame() {
	for i := range b.size {
		b.rbuf[i] = b.ring[i] * b.w[i]
	}
	b.fft.ForwardReal(b.spec, b.rbuf)

	var flux float64
	for i := range b.mag {
		m := 2 * cmplx.Abs(b.spec[i]) / b.gain
		if i == 0 || i == b.size/2 {
			m /= 2
		}
		b.mag[i] = m
		if i >= b.lo && i < b.hi && m > b.prev[i] {
			flux += m - b.prev[i]
		}
	}
	// Swap rather than copy: this frame's magnitudes are the next frame's
	// previous, and the old previous buffer is reused for the next magnitudes.
	b.mag, b.prev = b.prev, b.mag
	b.onFrame(b.start, flux)
}

// onFrame feeds one frame's flux to the peak picker. A frame is judged only
// once its successor arrives, so the frame before and after it are both on the
// table and the local-peak test has both sides.
func (b *OnsetBuilder) onFrame(start int64, flux float64) {
	if b.havePending {
		b.judge(b.pend, b.pendFlux, b.prevFlux, flux)
	}
	b.prevFlux = b.pendFlux
	b.pend = Onset{Sample: start, Time: float64(start) / b.rate, Strength: flux}
	b.pendFlux = flux
	b.havePending = true
}

// judge decides whether prev is an onset. It must be a strict local peak of
// flux -- stronger than the frame on each side -- and beat the adaptive mean of
// the frames that preceded it. The strict-stronger-than-successor rule means a
// flat plateau reports its first frame only, and a descending valley never
// reports at all.
//
// The minimum interval is enforced lazily. A qualifying peak while an event is
// still inside its interval replaces that event's candidate when stronger, so a
// run or a flam collapses to one hit. A qualifying peak beyond the interval
// closes the held event and opens the next; flushing only here, rather than the
// instant the interval expires, is what keeps a strong second strike from being
// discarded before it can be compared.
func (b *OnsetBuilder) judge(prev Onset, prevFlux, beforeFlux, nextFlux float64) {
	mean := b.localMean()
	b.pushHistory(prevFlux)

	isPeak := prevFlux > beforeFlux && prevFlux > nextFlux
	if !isPeak || !b.overThreshold(prevFlux, mean) {
		return
	}
	if !b.haveCand {
		b.open(prev)
		return
	}
	if prev.Sample < b.candExpiry {
		// Inside the held event's interval: keep its strongest frame. Equal flux
		// keeps the earlier time, which keeps the output deterministic.
		if prevFlux > b.candidate.Strength {
			b.candidate = prev
		}
		return
	}
	// A new strike beyond the interval: report the held event and start this one.
	b.flush()
	b.open(prev)
}

// open makes prev the held candidate of a new event.
func (b *OnsetBuilder) open(prev Onset) {
	b.candidate = prev
	b.haveCand = true
	b.candExpiry = prev.Sample + b.minGap
}

// overThreshold is the adaptive decision: flux must clear the absolute floor
// and the multiplier of the local mean. Both are needed, since the relative
// test is meaningless against a mean of rounding dust and the floor alone would
// not adapt to a loud passage.
func (b *OnsetBuilder) overThreshold(flux, mean float64) bool {
	return flux > b.floor && flux > b.threshold*mean
}

// localMean is the mean flux held in the history ring, zero before any frame
// has been seen. It excludes the frame being decided. Once the ring has wrapped,
// every slot is held and the oldest sits at histHead.
func (b *OnsetBuilder) localMean() float64 {
	if b.histN == 0 {
		return 0
	}
	var sum float64
	if b.histN < len(b.hist) {
		for _, v := range b.hist[:b.histN] {
			sum += v
		}
	} else {
		for _, v := range b.hist {
			sum += v
		}
	}
	return sum / float64(b.histN)
}

func (b *OnsetBuilder) pushHistory(flux float64) {
	if b.histN < len(b.hist) {
		b.hist[b.histN] = flux
		b.histN++
		return
	}
	b.hist[b.histHead] = flux
	b.histHead = (b.histHead + 1) % len(b.hist)
}

// flush reports the pending candidate and clears it.
func (b *OnsetBuilder) flush() {
	b.events = append(b.events, b.candidate)
	b.haveCand = false
	b.candidate = Onset{}
}

// Close finishes the track. The last transformed frame has no successor to
// prove it is a peak, so it is accepted on the adaptive threshold alone: that
// is what lets an impact in the final frame report rather than vanish. A
// pending candidate is then flushed. A partial last frame is not transformed:
// it is shorter than the window and would read as a frame of silence. The
// builder must not be written to again.
func (b *OnsetBuilder) Close() (*OnsetTrack, error) {
	if b.err != nil {
		return nil, b.err
	}
	if b.total < int64(b.size) {
		b.err = fmt.Errorf("analysis: %d samples is fewer than one %d point frame", b.total, b.size)
		return nil, b.err
	}
	if b.havePending {
		// No frame follows, so only the rising side of the peak is testable;
		// accept the last frame on that and the adaptive threshold. That is what
		// lets an impact in the final frame report rather than vanish.
		mean := b.localMean()
		b.pushHistory(b.pendFlux)
		if b.pendFlux > b.prevFlux && b.overThreshold(b.pendFlux, mean) {
			if !b.haveCand || b.pend.Sample >= b.candExpiry {
				if b.haveCand {
					b.flush()
				}
				b.open(b.pend)
			} else if b.pendFlux > b.candidate.Strength {
				b.candidate = b.pend
			}
		}
		b.havePending = false
	}
	if b.haveCand {
		b.flush()
	}
	return &OnsetTrack{
		Rate:       b.rate,
		Size:       b.size,
		Hop:        b.hop,
		Events:     b.events,
		Threshold:  b.threshold,
		HistorySec: float64(len(b.hist)*b.hop) / b.rate,
	}, nil
}

// OnsetTrackOf is the whole-signal form of OnsetBuilder and produces exactly
// what feeding the same samples to a builder in any number of pieces produces.
func OnsetTrackOf(x []float64, rate float64, opt OnsetOptions) (*OnsetTrack, error) {
	b, err := NewOnsetBuilder(rate, opt)
	if err != nil {
		return nil, err
	}
	if err := b.Write(x); err != nil {
		return nil, err
	}
	return b.Close()
}
