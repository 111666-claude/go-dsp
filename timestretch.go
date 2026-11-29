package dsp

import (
	"errors"
	"math"
	"math/cmplx"
)

// TimeStretcher changes the duration of a monophonic (single-channel) real
// signal without changing its pitch, using a phase vocoder: successive
// windowed analysis frames are transformed, their bin phases are propagated
// by the measured instantaneous frequency, and the frames are laid down again
// at a synthesis hop of factor times the analysis hop. A constant sinusoid
// keeps its frequency at any factor, because only the phase advance per
// analysis frame, and not the frame rate, sets each bin's frequency.
//
// Analysis frames normally overlap by 75 percent, at the recommended hop of
// N/4, and carry a periodic Hann window. Synthesis is weighted overlap-add --
// each frame is windowed again on the way out and the output at a sample is
// divided by the squared-window weight accumulated there -- so the gain is
// constant at any factor rather than only where the windows happen to overlap
// by 75 percent, and a factor of one reconstructs the interior of the stream
// to roundoff. The constructor bounds the factor so synthesis frames always
// overlap by at least half: factor*hop is kept within n/2, past which two
// frames meet only at their near-zero window edges and the weighted
// overlap-add would amplify roundoff into spikes.
//
// The vocoder works in float64 whatever F is: a phase unwrap in complex64
// loses the low bits of a phase it later has to add back, and an FFT of any
// useful length has a complex64 noise floor above the error the rest of the
// path aims for. Output samples are rounded to F on the way out.
//
// It implements Processor and additionally has Flush for the samples a frame
// still holds at end of stream: Process only releases positions a later frame
// could still touch, so a stream is Process calls followed by one Flush.
// Reset returns it to the constructor state. It is not safe for concurrent
// use.
type TimeStretcher[F Float] struct {
	sampleRate float64
	n          int // analysis window and FFT length, a power of two
	hopA       int // analysis hop, n/4
	hopS       float64
	factor     float64

	fft *FFT[complex128]

	win []float64 // periodic Hann window

	// weightFloor is the smallest synthesis weight a position may normalize
	// by. A window's peak squared weight is one, so at a window edge both the
	// numerator and the accumulated weight are roundoff-scale numbers whose
	// ratio is unstable; a position below this relative floor is a fade that
	// has not started and is left at zero.
	weightFloor float64

	// spec and time are the per-frame transform scratch, reused across frames.
	spec []complex128
	time []complex128

	// in holds unconsumed samples at absolute input position inBase.
	in     []F
	inBase int

	// frame is the number of frames synthesized so far, and thus the index of
	// the next frame, whose analysis start is frame*hopA.
	frame int

	// phaseA/phaseS are the analysis and synthesis phases after the last
	// processed frame, one entry per positive-frequency bin.
	phaseA  []float64
	phaseS  []float64
	started bool

	// out holds synthesized samples at absolute output position outBase, and
	// weight the synthesis-window energy each position accumulated. Dividing
	// the two at release makes the gain constant at any factor, since the
	// window overlap no longer has to be the 75 percent of factor one.
	out     []float64
	weight  []float64
	outBase int

	fed     int // total samples presented to Process
	emitted int // total samples released by Process and Flush
	done    bool
}

// NewTimeStretcher returns a phase vocoder for a real signal sampled at
// sampleRate Hz, with an n-point window and an analysis hop of hop samples,
// stretching durations by factor: factor above one lengthens, below one
// shortens. n must be a positive power of two of at least eight, hop must be
// in [1, n/2], factor must be positive and finite, and factor*hop must be at
// least one and at most n/2. The upper bound keeps the synthesis frames
// overlapping by half: with a larger synthesis hop two frames meet only at
// their window edges, where the window is nearly zero, and dividing the
// overlap-add by that near-zero weight amplifies roundoff into spikes. The
// sample type cannot be inferred and has to be given, as in
// NewTimeStretcher[float32](48000, 2048, 512, 1.5).
func NewTimeStretcher[F Float](sampleRate float64, n, hop int, factor float64) (*TimeStretcher[F], error) {
	switch {
	case !(sampleRate > 0) || math.IsInf(sampleRate, 0):
		return nil, errors.New("dsp: time stretcher needs a positive, finite sample rate")
	case n < 8 || n&(n-1) != 0:
		return nil, errors.New("dsp: time stretcher window must be a power of two of at least eight")
	case hop < 1 || hop > n/2:
		return nil, errors.New("dsp: time stretcher hop must be in [1, n/2]")
	case !(factor > 0) || math.IsInf(factor, 0):
		return nil, errors.New("dsp: time stretcher factor must be positive and finite")
	case factor*float64(hop) < 1:
		return nil, errors.New("dsp: time stretcher factor times hop must be at least one, or synthesis frames would not advance")
	case factor*float64(hop) > float64(n)/2:
		return nil, errors.New("dsp: time stretcher factor times hop must not exceed n/2, or synthesis frames overlap by less than half")
	}
	fft, err := NewFFT[complex128](n)
	if err != nil {
		return nil, err
	}
	s := &TimeStretcher[F]{
		sampleRate: sampleRate,
		n:          n,
		hopA:       hop,
		hopS:       factor * float64(hop),
		factor:     factor,
		fft:        fft,
		win:        make([]float64, n),
		spec:       make([]complex128, n),
		time:       make([]complex128, n),
		phaseA:     make([]float64, n/2+1),
		phaseS:     make([]float64, n/2+1),
	}
	// The periodic, DFT-even Hann window: n points span one full period. It is
	// applied on the way into each analysis frame and again on the way out of
	// each synthesis frame, and weighted overlap-add (see processFrame) divides
	// by the accumulated squared window, so any hop reconstructs with constant
	// gain. HannWindow gives the symmetric form, whose last point is non-zero,
	// so it is not the one wanted here.
	for k := range s.win {
		s.win[k] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(k)/float64(n))
	}
	// The peak squared window weight is one; require a millionth of it before
	// normalizing, so the first handful of fade points are not a 0/0 guess.
	s.weightFloor = 1e-6
	return s, nil
}

// SampleRate returns the rate the constructor was given.
func (s *TimeStretcher[F]) SampleRate() float64 { return s.sampleRate }

// Len returns the analysis window and FFT length.
func (s *TimeStretcher[F]) Len() int { return s.n }

// Hop returns the analysis hop in samples.
func (s *TimeStretcher[F]) Hop() int { return s.hopA }

// Factor returns the duration multiplier.
func (s *TimeStretcher[F]) Factor() float64 { return s.factor }

// OutputLen returns how many samples Process will write for that many more
// inputs, which is what dst has to have room for. It depends on how many
// frames the buffered and new samples complete and on the rounded synthesis
// hops, so ask it rather than multiplying by factor.
func (s *TimeStretcher[F]) OutputLen(inputs int) int {
	frames := max(0, (s.inBase+len(s.in)+inputs-s.n+s.hopA)/s.hopA)
	emitted := s.emitted
	if frames > s.frame {
		// The release rule of run, in the same frame counting: positions
		// through the synthesis start of the next frame are final.
		if end := min(s.synthStart(frames), s.targetLen(s.fed+inputs)); end > emitted {
			emitted = end
		}
	}
	return emitted - s.emitted
}

// Process consumes all of src and returns how many samples it wrote to dst,
// which is OutputLen(len(src)). It panics if dst is shorter than that, and
// panics on a NaN or infinite input rather than letting a non-finite sample
// poison every later frame's phases. dst may be the same slice as src: the
// output index runs behind the input index once the first frames complete,
// and input is copied into the internal buffer before anything is written.
func (s *TimeStretcher[F]) Process(dst []F, src []F) int {
	checkDst("TimeStretcher", len(dst), s.OutputLen(len(src)))
	if s.done {
		panic("dsp: TimeStretcher.Process after Flush; Reset to start another stream")
	}
	for _, v := range src {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			panic("dsp: TimeStretcher input must be finite")
		}
	}
	s.fed += len(src)
	s.in = append(s.in, src...)

	for s.availableFrames() > s.frame {
		s.processFrame()
	}
	return s.release(dst, s.targetLen(s.fed))
}

// Flush writes the samples still held in the tail frames and returns how many
// it wrote. Remaining input is zero-padded to a last frame, and frames are
// synthesized until the output reaches round(factor * total input) samples;
// any tail positions no frame covers are zero-filled rather than dropped. A
// stream shorter than one window yields silence, since no frame could carry
// it. After Flush, Process panics until Reset.
func (s *TimeStretcher[F]) Flush(dst []F) int {
	if s.done {
		panic("dsp: TimeStretcher.Flush called twice; Reset to start another stream")
	}
	s.done = true
	target := s.targetLen(s.fed)
	// Frame zero is always made when any sample arrived, zero-padded if the
	// stream is shorter than a window. After that, frames are made while their
	// analysis start still lies inside the real signal. The loop ends once the
	// output reaches its target length, with any uncovered tail zero-filled by
	// finish.
	for s.emitted < target && ((s.frame == 0 && s.fed > 0) || s.frame*s.hopA < s.fed) {
		s.processFrame()
	}
	return s.finish(dst, target)
}

// Reset drops every buffered sample and phase, returning the stretcher to the
// state its constructor left it. Allocated scratch is kept.
func (s *TimeStretcher[F]) Reset() {
	clear(s.in)
	clear(s.phaseA)
	clear(s.phaseS)
	clear(s.out)
	clear(s.weight)
	clear(s.spec)
	clear(s.time)
	s.in = s.in[:0]
	s.inBase = 0
	s.frame = 0
	s.started = false
	s.out = s.out[:0]
	s.weight = s.weight[:0]
	s.outBase = 0
	s.fed = 0
	s.emitted = 0
	s.done = false
}

// Stretch stretches src in one call, writing the result to dst and returning
// the number written, which is round(factor * len(src)). It panics if dst is
// shorter than that, and with the same non-finite-sample and post-Flush rules
// as Process. An empty src writes nothing.
func (s *TimeStretcher[F]) Stretch(dst, src []F) int {
	want := s.targetLen(len(src))
	if len(dst) < want {
		panic("dsp: TimeStretcher.Stretch dst is shorter than round(factor*len(src))")
	}
	n := s.Process(dst, src)
	n += s.Flush(dst[n:])
	return n
}

// availableFrames is the number of frames fully covered by the input buffer
// right now, counting from the next frame, frame zero at input position zero.
// A frame needs a whole window of n samples; the hop only says how far apart
// the windows start.
func (s *TimeStretcher[F]) availableFrames() int {
	available := s.inBase + len(s.in)
	return max(0, (available-s.n+s.hopA)/s.hopA)
}

// targetLen is the final output length for total input samples: nearest
// integer to factor times it, never negative.
func (s *TimeStretcher[F]) targetLen(total int) int {
	return max(0, int(math.Round(s.factor*float64(total))))
}

// synthStart is the absolute output position at which frame m begins, the
// running sum of synthesis hops rounded once per frame so frame m starts on a
// whole sample.
func (s *TimeStretcher[F]) synthStart(m int) int {
	return int(math.Round(float64(m) * s.hopS))
}

// processFrame synthesizes the next frame, frame zero at input position zero.
// Samples past the end of the input read as zero, which is how Flush pads the
// last frame.
func (s *TimeStretcher[F]) processFrame() {
	m := s.frame
	frameStart := m * s.hopA
	aOffset := frameStart - s.inBase

	spec, time := s.spec, s.time
	for k := range s.n {
		var v float64
		idx := aOffset + k
		if idx >= 0 && idx < len(s.in) {
			v = float64(s.in[idx])
		} // out-of-range reads are zero: pre-roll before inBase and tail padding
		time[k] = complex(v*s.win[k], 0)
	}
	s.fft.Forward(spec, time)

	if !s.started {
		// The first frame seeds both phase tracks with the measured phases, so
		// the output begins in phase with the input.
		for k := range s.phaseA {
			s.phaseA[k] = cmplx.Phase(spec[k])
			s.phaseS[k] = s.phaseA[k]
		}
		s.started = true
	} else {
		for k := range s.phaseA {
			phase := cmplx.Phase(spec[k])
			// Expected phase advance at bin k over one analysis hop, minus the
			// measured advance; wrap the difference into (-pi, pi].
			expected := 2 * math.Pi * float64(k) * float64(s.hopA) / float64(s.n)
			delta := phase - s.phaseA[k] - expected
			delta -= 2 * math.Pi * math.Round(delta/(2*math.Pi))
			// True frequency in bins, propagated to the synthesis side over the
			// (fractional) synthesis hop.
			freq := (expected + delta) * float64(s.n) / (2 * math.Pi * float64(s.hopA))
			s.phaseS[k] += 2 * math.Pi * freq * s.hopS / float64(s.n)
			s.phaseA[k] = phase
		}
	}

	// Rotate every positive-frequency bin to its propagated synthesis phase,
	// keeping the analysis magnitude. The negative bins are rebuilt from the
	// positive ones so the IFFT sees a conjugate-symmetric, real-valued
	// spectrum; touching only the phases leaves the forward magnitudes intact
	// instead of doubling them. DC and Nyquist are real and stay on the real
	// axis with their measured magnitudes.
	for k := 1; k < s.n/2; k++ {
		mag := cmplx.Abs(spec[k])
		spec[k] = cmplx.Rect(mag, s.phaseS[k])
		spec[s.n-k] = cmplx.Rect(mag, -s.phaseS[k])
	}
	spec[0] = complex(cmplx.Abs(spec[0]), 0)
	spec[s.n/2] = complex(cmplx.Abs(spec[s.n/2]), 0)

	s.fft.Inverse(time, spec)

	// Weighted overlap-add. The IFFT already returns the analysis-windowed
	// frame x*w; one more window multiply on the way out makes the numerator
	// x*w^2, and the denominator accumulates w^2 over the frames covering each
	// sample. Dividing the two at release makes the gain the window's own at
	// every position, constant however the factor spaces the frames, instead
	// of drifting with the overlap count.
	relStart := s.synthStart(m) - s.outBase
	end := relStart + s.n
	if end > len(s.out) {
		grow := end - len(s.out)
		s.out = append(s.out, make([]float64, grow)...)
		s.weight = append(s.weight, make([]float64, grow)...)
	}
	for k := range s.n {
		ww := s.win[k] * s.win[k]
		s.out[relStart+k] += real(time[k]) * s.win[k]
		s.weight[relStart+k] += ww
	}

	// A frame reads a full window starting at frameStart, so retain the
	// n-hop samples before the next frame's start; dropping more would leave
	// its window pointing before the buffer.
	keepFrom := frameStart + s.hopA - (s.n - s.hopA)
	if keepFrom > s.inBase {
		drop := keepFrom - s.inBase
		s.in = append(s.in[:0], s.in[drop:]...)
		s.inBase = keepFrom
	}
	s.frame++
}

// release moves finalized output samples into dst, capped at the current
// target length, normalizing each by the synthesis weight it accumulated and
// compacting the internal buffers.
func (s *TimeStretcher[F]) release(dst []F, target int) int {
	end := s.emitted
	if s.frame > 0 {
		// Positions through the start of the next frame are final: no frame
		// synthesized later overlaps them.
		if upTo := min(s.synthStart(s.frame), target); upTo > end {
			end = upTo
		}
	}
	n := end - s.emitted
	if n == 0 {
		return 0
	}
	rel := s.emitted - s.outBase
	for i := range n {
		// Below the floor the position is a window-edge fade whose numerator
		// and weight are both roundoff-scale; leave it at zero rather than
		// dividing two tiny numbers.
		if s.weight[rel+i] >= s.weightFloor {
			dst[i] = F(s.out[rel+i] / s.weight[rel+i])
		}
	}
	s.out = append(s.out[:0], s.out[rel+n:]...)
	s.weight = append(s.weight[:0], s.weight[rel+n:]...)
	s.outBase = end
	s.emitted = end
	return n
}

// finish is Flush's release: every position up to target is emitted,
// normalizing by weight where a frame covered it and zero-filling any the
// frames did not reach.
func (s *TimeStretcher[F]) finish(dst []F, target int) int {
	end := min(target, s.outBase+len(s.out))
	n := end - s.emitted
	rel := s.emitted - s.outBase
	for i := range n {
		if s.weight[rel+i] >= s.weightFloor {
			dst[i] = F(s.out[rel+i] / s.weight[rel+i])
		}
	}
	if end < target {
		// Uncovered tail: zero-fill rather than return a short buffer silently.
		for i := end - s.emitted; i < target-s.emitted; i++ {
			var zero F
			dst[i] = zero
		}
		n = target - s.emitted
	}
	s.out = s.out[:0]
	s.weight = s.weight[:0]
	s.outBase = end
	s.emitted += n
	return n
}
