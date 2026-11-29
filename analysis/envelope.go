package analysis

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"samuelks.com/dsp"
)

// EnvelopeOptions tunes SpectralEnvelope.
//
// The zero value is the default throughout.
type EnvelopeOptions struct {
	// Cepstrum is where the cepstrum is truncated, in seconds of quefrency:
	// the point above which everything is treated as the excitation's buzz
	// rather than the vocal tract's envelope.
	//
	// The fundamental puts its first rahmonic at 1/f0 -- 8 ms for a 120 Hz
	// voice, 3.3 ms for 300 Hz -- and the tract's own resonances are broad
	// enough to live below about 2 ms. Zero selects 3 ms, which sits between
	// the two for a voice of a few hundred hertz. Shortening it smooths more;
	// lengthening it past the tract's detail lets the harmonics back in as
	// ripple, and past 1/f0 it reproduces the excitation itself. A truncation
	// that is a large fraction of the frame's own length cannot smooth
	// anything, and the result says so in Warnings.
	Cepstrum float64

	// Window is applied to the frame before the transform, over len(x) points.
	// Nil selects Hann, the usual choice for a speech frame: narrow enough to
	// keep neighboring harmonics apart and quiet enough that one strong
	// harmonic does not fabricate a formant by its sidelobes. A custom window
	// is divided out by its own mean, so it changes the shape and not the
	// scale.
	Window func([]float64)

	// ProminenceDB is how far a local maximum must rise above its key col
	// before it counts as a peak: the higher of the two lowest points between
	// it and the next higher point on each side. Zero selects 3 dB.
	//
	// A local maximum alone is too weak a rule: the envelope of a smoothed
	// spectrum still carries the ripple left by the harmonics near the
	// truncation, and every ripple is a local maximum. Prominence ignores those
	// -- they dip by a fraction of a decibel -- while a resonance, which is a
	// broad rise and fall, clears several decibels. A negative or non-finite
	// value is rejected; set a very small one to report every local maximum.
	ProminenceDB float64
}

// defaultCepstrumSeconds is the truncation used when EnvelopeOptions.Cepstrum
// is zero: 3 ms keeps the vocal tract's formants and drops the harmonics of a
// voice above about 330 Hz. A lower fundamental needs a shorter truncation, or
// its own harmonics come back as ripple; see EnvelopeOptions.Cepstrum.
const defaultCepstrumSeconds = 3e-3

// defaultProminenceDB is how far a peak must stand above its saddles, chosen to
// sit above the ripple of a smoothed harmonic spectrum and below a formant.
const defaultProminenceDB = 3

// cepstrumFloorDB is how far below the strongest bin a zero bin is placed
// before the logarithm. A logarithm of zero is not a number, and leaving one
// in would make every envelope with a genuinely empty bin unusable. Bounding
// it relative to the frame's own peak keeps the floor moving with the signal,
// so the whole construction stays gain-equivariant.
const cepstrumFloorDB = -120

// envelopeMinFrame is the shortest frame a spectral envelope is defined for.
// Two samples are the smallest transform with a frequency axis, and a shorter
// one has neither a DC nor a Nyquist bin to put an envelope on.
const envelopeMinFrame = 2

// SpectralEnvelope is a smooth magnitude envelope of one frame of a signal,
// with one point per non-negative transform bin.
type SpectralEnvelope struct {
	Rate float64

	// Freq is the frequency of each bin in Hz, from 0 through Rate/2
	// inclusive, spaced Rate/N where N is the smallest power of two at least
	// the frame length. That is the convention dsp.Spectrum and the
	// spectrogram already use, so the bins line up with theirs.
	Freq []float64

	// Mag is the envelope's amplitude at each frequency. It carries the
	// frame's own scale -- a full-scale sinusoid peaks near one -- so what it
	// is useful for is its shape. Scaling every sample of the frame by g
	// scales Mag by g and moves no peak.
	Mag []float64

	// Peaks holds the bin indices of the envelope's local maxima that clear
	// ProminenceDB over their key col, ascending. The prominence rule is what
	// makes these stable: a maximum that rises by a fraction of a decibel is
	// the ripple an imperfectly smoothed harmonic leaves behind, and it comes
	// and goes with the frame, while a resonance clears it by several. A flat
	// envelope reports none, and DC and Nyquist are never candidates, so an
	// edge does not read as a resonance either. These are the formants, and
	// their positions, unlike their heights, do not depend on the frame's
	// gain.
	Peaks []int

	// Cepstrum is the truncation actually used, in seconds of quefrency. The
	// requested value is rounded to a whole sample of quefrency, and clamped to
	// the shortest and the longest the frame can resolve; the clamps are
	// reported in Warnings.
	Cepstrum float64

	// Floor is the quefrency-independent part of the cepstrum: the natural
	// logarithm of amplitude the envelope would have if every quefrency above
	// zero were discarded. Scaling the frame by g adds ln(g) to it and leaves
	// the rest of the shape alone. It is negative infinity for silence.
	Floor float64

	// Uniform is set when the frame's spectrum is already flat, so there is no
	// shape to find and no peaks to report: silence, a single sample, or any
	// frame whose transform has a constant magnitude. Mag is then constant. The
	// test is exact rather than approximate, so a merely smooth frame is still
	// smoothed.
	Uniform bool

	// Warnings records anything that limits the result.
	Warnings []string
}

// PeakHz returns the frequency in Hz of the i-th peak in Peaks.
func (e *SpectralEnvelope) PeakHz(i int) float64 { return e.Freq[e.Peaks[i]] }

// SpectralEnvelopeOf returns the smooth magnitude envelope of the window frame
// x, a single mono block of samples at rate.
//
// It is the real cepstrum with its high quefrencies removed: transform the
// frame, take the logarithm of the magnitude, transform back, zero everything
// above opt.Cepstrum, and transform forward again. The logarithm turns the
// product of an excitation and a tract into a sum, and the truncation throws
// the excitation's fast ripple away, so what comes back is the slow shape the
// tract imposed. That is the difference between a vowel and its harmonics: an
// FFT peak list of a voiced frame reports the fundamental and a dozen nearly
// equal lines above it, while this reports the two or three resonances that
// shaped them.
//
// The scale is the transform's, divided by the window's coherent gain, so a
// full-scale sinusoid that the envelope retains reads about one. The absolute
// height is the least meaningful part of the result: scaling the input by g
// scales the envelope by g, adds ln(g) to Floor, and leaves Peaks and the
// frequencies exactly as they were.
//
// The frame is transformed as it arrives, so this is one frame and not an
// estimate over a stream; call it per frame with the windows a
// SpectrogramBuilder would cut. A frame shorter than the next power of two is
// zero-padded, which only interpolates the bins. x is not modified.
//
// Degenerate frames are answered rather than rejected. Silence, and any frame
// whose spectrum is already flat, come back with Uniform set, a constant Mag
// and no Peaks. A frequency bin that comes out exactly zero is placed at
// cepstrumFloorDB below the strongest bin before the logarithm, rather than
// becoming a negative infinity that would poison the whole frame. A non-finite
// sample is different in kind: an infinite or NaN value is not a quiet bin but
// the ruin of a transform that mixes every sample with every other, and it is
// an error.
func SpectralEnvelopeOf(x []float64, rate float64, opt EnvelopeOptions) (*SpectralEnvelope, error) {
	if !(rate > 0) {
		return nil, fmt.Errorf("analysis: a sample rate of %g", rate)
	}
	if len(x) == 0 {
		return nil, errors.New("analysis: no samples to transform")
	}
	if len(x) < envelopeMinFrame {
		return nil, fmt.Errorf("analysis: a frame of %d samples has no spectrum to smooth; at least %d are needed",
			len(x), envelopeMinFrame)
	}
	for i, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("analysis: sample %d is %v, not a finite number", i, v)
		}
	}

	quef := opt.Cepstrum
	if math.IsNaN(quef) || math.IsInf(quef, 0) || quef < 0 {
		return nil, fmt.Errorf("analysis: cepstrum truncation %g s; it must be finite and positive, or zero for the default", quef)
	}
	if quef == 0 {
		quef = defaultCepstrumSeconds
	}
	prom := opt.ProminenceDB
	if prom == 0 {
		prom = defaultProminenceDB
	}
	if math.IsNaN(prom) || math.IsInf(prom, 0) || prom < 0 {
		return nil, fmt.Errorf("analysis: peak prominence %g dB; it must be finite and not negative, or zero for the default", prom)
	}

	nx := len(x)
	n := roundPow2(nx, nx)

	// The window spans the frame, not the padded transform. A frame of fewer
	// than three points gets none: a taper that is zero at both ends would zero
	// the whole frame, and there is nothing to taper over anyway.
	w := make([]float64, nx)
	switch {
	case opt.Window != nil:
		opt.Window(w)
	case nx >= 3:
		dsp.HannWindow(w)
	default:
		for i := range w {
			w[i] = 1
		}
	}
	var gain float64
	for _, v := range w {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("analysis: the window has a non-finite point")
		}
		gain += v
	}
	gain /= float64(nx)
	if !(gain > 0) {
		return nil, errors.New("analysis: the window averages zero, so it has no scale to divide out")
	}

	buf := make([]float64, n)
	for i, v := range x {
		buf[i] = v * w[i] / gain
	}

	f, err := dsp.NewFFT[complex128](n)
	if err != nil {
		return nil, err
	}
	spec := make([]complex128, n)
	f.ForwardReal(spec, buf)

	// The two-sided amplitude scale: a cosine of amplitude one reads one in
	// both its bin and the mirror bin. Using it on every bin, DC and Nyquist
	// included, keeps the log spectrum even, which is what makes the cepstrum
	// real and even.
	scale := 2 / float64(nx)
	amp := make([]float64, n)
	var peak float64
	for i := range n {
		amp[i] = cmplx.Abs(spec[i]) * scale
		peak = math.Max(peak, amp[i])
	}

	half := n/2 + 1
	e := &SpectralEnvelope{Rate: rate}
	e.Freq = make([]float64, half)
	for i := range e.Freq {
		e.Freq[i] = float64(i) * rate / float64(n)
	}
	e.Mag = make([]float64, half)
	// The truncation in whole samples of quefrency. The quefrency axis is
	// sampled at 1/rate whatever the padded transform length is, so q follows
	// the rate and not n.
	q := clampCepstrum(quef, rate, n, e)

	// A flat spectrum has no shape, and taking it through the cepstrum would
	// leave the answer to whatever the arithmetic rounds a constant into: a
	// peak or two of pure noise. Answer it directly instead, with the
	// truncation it was asked for and nothing for it to do.
	if peak == 0 || isFlat(amp) {
		e.Uniform = true
		for i := range e.Mag {
			e.Mag[i] = peak
		}
		if peak == 0 {
			e.Floor = math.Inf(-1)
		} else {
			e.Floor = math.Log(peak)
		}
		return e, nil
	}

	// Logarithm of the amplitude, with empty bins bounded below the frame's own
	// peak rather than at minus infinity.
	floorAmp := peak * math.Pow(10, cepstrumFloorDB/20)
	logSpec := make([]complex128, n)
	for i := range n {
		a := math.Max(amp[i], floorAmp)
		logSpec[i] = complex(math.Log(a), 0)
	}

	// Real cepstrum, then the lifter: keep 0..q and its mirror, discard the
	// rest. The log spectrum of a real frame is even, so the cepstrum is real
	// and even, and keeping both halves of each quefrency keeps it so.
	cep := make([]complex128, n)
	f.Inverse(cep, logSpec)
	for k := q + 1; k < n-q; k++ {
		cep[k] = 0
	}
	e.Floor = real(cep[0])

	recon := make([]complex128, n)
	f.Forward(recon, cep)
	for i := range e.Mag {
		e.Mag[i] = math.Exp(real(recon[i]))
	}

	// Local maxima away from the edges, kept only if they stand prom dB above
	// their key col. Strict on both sides, so a plateau -- which a flat or
	// nearly flat envelope is -- reports nothing.
	for i := 1; i < half-1; i++ {
		m := e.Mag[i]
		if !(m > e.Mag[i-1] && m > e.Mag[i+1]) {
			continue
		}
		if dbAmplitude(m/e.col(i)) >= prom {
			e.Peaks = append(e.Peaks, i)
		}
	}
	return e, nil
}

// col returns the key col of the peak at i: the higher of the lowest points on
// either side before the envelope climbs back above the peak. It is the saddle
// a walker descending from the peak would have to cross on each side but one,
// and the standard measure of how much of a peak the maximum really is. The
// envelope is smooth and positive here, so the col is a positive amplitude.
func (e *SpectralEnvelope) col(i int) float64 {
	peak := e.Mag[i]
	side := func(dir int) float64 {
		low := math.Inf(1)
		for j := i + dir; j >= 0 && j < len(e.Mag); j += dir {
			if e.Mag[j] > peak {
				break
			}
			low = math.Min(low, e.Mag[j])
		}
		return low
	}
	return math.Max(side(-1), side(1))
}

// isFlat reports whether every amplitude is the same to within rounding, which
// a zero-padded impulse, silence and any frame with a constant spectral
// magnitude all are.
func isFlat(amp []float64) bool {
	if len(amp) < 2 {
		return true
	}
	a := amp[0]
	for _, b := range amp[1:] {
		d := math.Abs(a - b)
		if d > 1e-12*math.Max(math.Abs(a), math.Abs(b)) {
			return false
		}
	}
	return true
}

// clampCepstrum returns the truncation in whole samples of quefrency, clamped
// to what the frame can resolve, and records it on e along with a warning when
// either end clamped. At least one sample is kept: with none the cepstrum is the
// bare mean and every envelope is flat. At most half the frame is kept: past
// that every quefrency survives and the "envelope" is the spectrum itself.
func clampCepstrum(quef, rate float64, n int, e *SpectralEnvelope) int {
	q := int(math.Round(quef * rate))
	switch {
	case q > n/2:
		q = n / 2
		e.Warnings = append(e.Warnings, fmt.Sprintf(
			"a truncation of %g s reaches half the %d point frame; the envelope follows the spectrum rather than smoothing it", quef, n))
	case q < 1:
		q = 1
		e.Warnings = append(e.Warnings, fmt.Sprintf(
			"a truncation of %g s is shorter than one sample of quefrency at %g Hz; using %g s", quef, rate, float64(q)/rate))
	}
	e.Cepstrum = float64(q) / rate
	return q
}
