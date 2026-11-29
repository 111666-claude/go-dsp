package fingerprint

import (
	"cmp"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"samuelks.com/dsp"
)

// Bands is a frequency range in Hz.
type Bands struct {
	Low, High float64
}

// Options describes how a fingerprint is extracted. A zero-valued Options other
// than Rate is valid: every field selects a default.
type Options struct {
	// Rate is the sample rate of the PCM, in Hz. It is required.
	Rate float64

	// Bands bounds the spectrum the peaks are chosen from. The zero value
	// selects 300 Hz to 3000 Hz, the band a spoken prompt or a short alert
	// mostly lives in. High is clamped to the Nyquist frequency, so an 8 kHz
	// capture keeps the whole default band.
	Bands Bands

	// Frame is the transform length: a frame covers Frame/Rate seconds. Zero
	// selects the power of two nearest 23 ms at Rate, which is 1024 points at
	// 44.1 or 48 kHz.
	Frame int

	// Hop is the number of samples between frames. Zero selects Frame/4.
	Hop int

	// MaxPeaks is how many peaks one frame may contribute, the strongest local
	// maxima that stand PeakFloor dB above the frame's mean band magnitude.
	// Zero selects 6.
	MaxPeaks int

	// PeakFloor is the minimum height of a peak above the frame's mean bin
	// magnitude, in dB. Zero selects 10. It is positive: nothing under the
	// floor is a peak, and a frame whose whole band is under it contributes
	// none.
	PeakFloor float64

	// MinDt and MaxDt bound the time gap between the two peaks of a pair, in
	// seconds. MaxDt zero selects 0.5. MinDt may be zero, since a peak may be
	// paired with another peak in its own frame; MaxDt must be at least MinDt.
	MinDt, MaxDt float64

	// PairsPerPeak is how many later peaks each peak is paired with, the next
	// ones in time that fall in the MaxDt window. Zero selects 4.
	PairsPerPeak int
}

// Layout is the validated, resolved form of Options: what the Fingerprint was
// actually built with.
//
// Frame and Hop are in samples; DtMin and DtMax are in frames, the unit a
// Pair's Dt is stored in, and BinHz is the frequency width of one spectrum bin.
type Layout struct {
	Rate     float64 `json:"rate"`
	Frame    int     `json:"frame"`
	Hop      int     `json:"hop"`
	LowHz    float64 `json:"lowHz"`
	HighHz   float64 `json:"highHz"`
	BinHz    float64 `json:"binHz"`
	MaxPeaks int     `json:"maxPeaks"`
	PeakDB   float64 `json:"peakDB"`
	DtMin    int     `json:"dtMin"`
	DtMax    int     `json:"dtMax"`
	Pairs    int     `json:"pairsPerPeak"`
}

// defaults for the fields whose zero value selects one.
const (
	defaultLowHz    = 300
	defaultHighHz   = 3000
	defaultMaxPeaks = 6
	defaultPeakDB   = 10
	defaultMaxDt    = 0.5
	defaultPairs    = 4
)

// newLayout validates opt and fills in its defaults. Each error names the
// option that was rejected.
func newLayout(opt Options) (Layout, error) {
	if !(opt.Rate > 0) || math.IsInf(opt.Rate, 0) {
		return Layout{}, fmt.Errorf("fingerprint: sample rate of %g", opt.Rate)
	}
	if opt.Frame < 0 {
		return Layout{}, fmt.Errorf("fingerprint: frame of %d samples", opt.Frame)
	}
	if opt.Hop < 0 {
		return Layout{}, fmt.Errorf("fingerprint: hop of %d samples", opt.Hop)
	}
	if opt.MaxPeaks < 0 {
		return Layout{}, fmt.Errorf("fingerprint: maximum peaks of %d", opt.MaxPeaks)
	}
	if opt.PairsPerPeak < 0 {
		return Layout{}, fmt.Errorf("fingerprint: pairs per peak of %d", opt.PairsPerPeak)
	}

	bands := opt.Bands
	if bands == (Bands{}) {
		bands = Bands{Low: defaultLowHz, High: defaultHighHz}
	}
	if !(bands.Low >= 0) || math.IsInf(bands.Low, 0) {
		return Layout{}, fmt.Errorf("fingerprint: band low edge of %g Hz", bands.Low)
	}
	if !(bands.High > bands.Low) || math.IsInf(bands.High, 0) {
		return Layout{}, fmt.Errorf("fingerprint: band of %g to %g Hz", bands.Low, bands.High)
	}
	high := min(bands.High, opt.Rate/2)
	if high <= bands.Low {
		return Layout{}, fmt.Errorf("fingerprint: the band %g to %g Hz is empty below Nyquist at %g Hz",
			bands.Low, bands.High, opt.Rate)
	}

	frame := opt.Frame
	if frame == 0 {
		frame = FrameSize(opt.Rate, 0.023)
	}
	if frame < 2 {
		return Layout{}, fmt.Errorf("fingerprint: frame of %d samples captures no frequency", frame)
	}
	if frame&(frame-1) != 0 {
		return Layout{}, fmt.Errorf("fingerprint: frame of %d samples is not a power of two", frame)
	}
	hop := opt.Hop
	if hop == 0 {
		hop = max(1, frame/4)
	}

	maxPeaks := opt.MaxPeaks
	if maxPeaks == 0 {
		maxPeaks = defaultMaxPeaks
	}
	floor := opt.PeakFloor
	if floor == 0 {
		floor = defaultPeakDB
	}
	if !(floor > 0) || math.IsInf(floor, 0) {
		return Layout{}, fmt.Errorf("fingerprint: peak floor of %g dB", floor)
	}
	pairs := opt.PairsPerPeak
	if pairs == 0 {
		pairs = defaultPairs
	}

	if !(opt.MinDt >= 0) || math.IsInf(opt.MinDt, 0) {
		return Layout{}, fmt.Errorf("fingerprint: minimum pair spacing of %g s", opt.MinDt)
	}
	dtMax := opt.MaxDt
	if dtMax == 0 {
		dtMax = defaultMaxDt
	}
	if !(dtMax > 0) || math.IsInf(dtMax, 0) {
		return Layout{}, fmt.Errorf("fingerprint: maximum pair spacing of %g s", dtMax)
	}
	if dtMax < opt.MinDt {
		return Layout{}, fmt.Errorf("fingerprint: pair spacing of %g to %g s", opt.MinDt, dtMax)
	}

	binHz := opt.Rate / float64(frame)
	hopSeconds := float64(hop) / opt.Rate
	minFrames := max(0, int(math.Round(opt.MinDt/hopSeconds)))
	maxFrames := int(math.Round(dtMax / hopSeconds))
	if maxFrames < max(1, minFrames) {
		return Layout{}, fmt.Errorf("fingerprint: pair spacing of %g to %g s is %d frames with a hop of %d samples",
			opt.MinDt, dtMax, maxFrames, hop)
	}

	return Layout{
		Rate:     opt.Rate,
		Frame:    frame,
		Hop:      hop,
		LowHz:    bands.Low,
		HighHz:   high,
		BinHz:    binHz,
		MaxPeaks: maxPeaks,
		PeakDB:   floor,
		DtMin:    minFrames,
		DtMax:    maxFrames,
		Pairs:    pairs,
	}, nil
}

// FrameSize returns the power of two nearest rate*seconds, clamped to at least
// 64 points. A non-positive argument returns 1024, the default frame at audio
// rates.
func FrameSize(rate, seconds float64) int {
	if !(rate > 0) || !(seconds > 0) {
		return 1024
	}
	n := rate * seconds
	size := 64
	for float64(size)*2 <= n {
		size <<= 1
	}
	// size is the largest power of two not above n. Take the next one up only
	// when it is the nearer of the two, so the frame stays the length that was
	// asked for rather than always doubling.
	if n/float64(size) > float64(size*2)/n {
		size <<= 1
	}
	return size
}

// Peak is one landmark: a local maximum of a frame's spectrum, at the frame
// center Time seconds and frequency Freq Hz.
type Peak struct {
	Time, Freq float64
	// Frame is the zero-based frame index and Bin the zero-based spectrum bin.
	Frame, Bin int
	// Amp is the peak magnitude divided by the mean magnitude of the frame's
	// band. It is recorded for inspection and is not used for matching, which
	// is why a gain change may move it but never a pair.
	Amp float64
}

// Pair is the landmark a hash is made of: an anchor peak at (T1, F1) and a
// later peak at (T2, F2), Dt frames after it.
type Pair struct {
	T1, F1, T2, F2 float64
	Dt             int
}

// Fingerprint is the landmarks of one recording together with the Layout that
// produced them.
type Fingerprint struct {
	Layout Layout
	Peaks  []Peak
	Pairs  []Pair
	// Frames is how many frames were analyzed. A recording shorter than one
	// frame has none, and so has no peaks.
	Frames int
}

// Analyze extracts a fingerprint from mono PCM, which it does not modify.
//
// Every frame is windowed, transformed without zero-padding, and reduced to its
// MaxPeaks strongest local maxima in the band that stand PeakFloor dB above the
// frame's own mean band magnitude. The mean is per frame, so a loud frame and a
// quiet one each get peaks, and a global gain moves every magnitude by the same
// dB without changing which ones are kept. Silence, an all-zero frame and a
// recording shorter than one frame give an empty fingerprint rather than an
// error.
func Analyze(x []float64, opt Options) (*Fingerprint, error) {
	l, err := newLayout(opt)
	if err != nil {
		return nil, err
	}
	fp := &Fingerprint{Layout: l}
	if len(x) < l.Frame {
		return fp, nil
	}
	fft, err := dsp.NewFFT[complex128](l.Frame)
	if err != nil {
		return nil, err
	}

	w := make([]float64, l.Frame)
	dsp.HannWindow(w)
	winBuf := make([]float64, l.Frame)
	spec := make([]complex128, l.Frame)

	bins := l.Frame/2 + 1
	// The band is a frequency range, so the first bin at or above its low edge
	// and the last at or below its high edge are the ones inside it. That keeps
	// a high edge exactly on a bin from admitting its neighbor's leakage.
	loBin := max(1, int(math.Ceil(l.LowHz/l.BinHz)))
	hiBin := min(bins-1, int(math.Floor(l.HighHz/l.BinHz)))
	if hiBin < loBin {
		return fp, nil
	}
	span := hiBin - loBin + 1

	floorRatio := math.Pow(10, l.PeakDB/20)
	mags := make([]float64, span)
	var cands []Peak
	frames := 0

	for start, frame := 0, 0; start+l.Frame <= len(x); start, frame = start+l.Hop, frame+1 {
		copy(winBuf, x[start:start+l.Frame])
		for i := range winBuf {
			winBuf[i] *= w[i]
		}
		fft.ForwardReal(spec, winBuf)
		frames++

		var sum float64
		for i := range span {
			m := cmplx.Abs(spec[loBin+i])
			mags[i] = m
			sum += m
		}
		// A frame of zeros transforms to zeros, and a frame holding only
		// non-finite samples has no usable mean; either contributes no peaks.
		mean := sum / float64(span)
		if !(mean > 0) || math.IsInf(mean, 0) {
			continue
		}

		// Candidates are ordered by height and then by the lower bin, so a tie
		// between two equally strong peaks picks the one the recording's
		// frequency axis orders first.
		cands = cands[:0]
		for i := range span {
			a := mags[i]
			if a <= mean*floorRatio {
				continue
			}
			if i > 0 && !(mags[i] >= mags[i-1]) {
				continue
			}
			if i+1 < span && !(mags[i] >= mags[i+1]) {
				continue
			}
			cands = append(cands, Peak{
				Time:  float64(start+l.Frame/2) / l.Rate,
				Freq:  float64(loBin+i) * l.BinHz,
				Frame: frame,
				Bin:   loBin + i,
				Amp:   a / mean,
			})
		}
		slices.SortFunc(cands, func(a, b Peak) int {
			if c := cmp.Compare(b.Amp, a.Amp); c != 0 {
				return c
			}
			return cmp.Compare(a.Bin, b.Bin)
		})
		if len(cands) > l.MaxPeaks {
			cands = cands[:l.MaxPeaks]
		}
		fp.Peaks = append(fp.Peaks, cands...)
	}
	fp.Frames = frames

	// Frame order is already increasing, and within a frame the sort above
	// ordered by height. The recorded order is by frame, then bin, so the
	// fingerprint does not depend on which peak happened to be loudest.
	slices.SortFunc(fp.Peaks, func(a, b Peak) int {
		if c := cmp.Compare(a.Frame, b.Frame); c != 0 {
			return c
		}
		return cmp.Compare(a.Bin, b.Bin)
	})
	fp.Pairs = makePairs(fp.Peaks, l)
	return fp, nil
}

// makePairs pairs each peak with the next Pairs peaks in time whose frame gap
// lies in DtMin..DtMax. Peaks are ordered by frame, so the scan for later
// targets stops at the first one past DtMax and every pair is in range. The
// result follows the peak order: anchor time, then anchor frequency, then
// target time and frequency.
func makePairs(peaks []Peak, l Layout) []Pair {
	var pairs []Pair
	for i := range peaks {
		n := 0
		for j := i + 1; j < len(peaks); j++ {
			dt := peaks[j].Frame - peaks[i].Frame
			if dt > l.DtMax {
				break
			}
			if dt < l.DtMin {
				continue
			}
			pairs = append(pairs, Pair{
				T1: peaks[i].Time, F1: peaks[i].Freq,
				T2: peaks[j].Time, F2: peaks[j].Freq,
				Dt: dt,
			})
			if n++; n == l.Pairs {
				break
			}
		}
	}
	return pairs
}
