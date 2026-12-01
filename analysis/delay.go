package analysis

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
)

// Signed inter-channel delay estimation and alignment for two PCM channels.
//
// PairBuilder answers the same-instant question: are A and B the same signal
// at frame index i? Two microphones recording one performance are rarely
// frame-aligned -- capsule spacing, separate converters and different preamp
// latencies shift one channel by a handful of samples, and a polarity-flipped
// capsule or a different preamp gain changes the sign and level without
// changing what the two channels have in common. EstimateDelay searches the
// bounded lag range [-MaxDelay, MaxDelay] for the shift that makes the two
// channels match, using a centered normalized correlation that is invariant to
// gain and polarity.
//
// Sign convention, shared by Offset and DelayOverlap: Offset is how many
// samples B is delayed relative to A. The shared material obeys
//
//	B[t] ~= Gain * Polarity * A[t-Offset]
//
// so a source shifted to the right by seven samples and inverted in B yields
// Offset == +7, Polarity == -1. The interval returned in Overlap is exactly
// the region where that relation is defined; cropping A to [AStart, AEnd) and
// B to [BStart, BEnd) gives two equal-length slices whose index k holds the
// same source instant, with no padded or non-overlapping samples included.

// MinDelayConfidence is the smallest |Pearson correlation| at the chosen lag
// for an estimate to be called Reliable. The correlation is gain- and
// polarity-invariant by construction: an exact shifted copy, at any level and
// either sign, reads essentially 1.0. Below this floor the channels do not
// share enough coherent material for a shift to be trusted.
const MinDelayConfidence = 0.6

// MinDelayOverlap is the minimum number of paired samples at the chosen lag
// needed for a correlation to be more than a handful of coincident samples.
// Shorter material is reported DelayTooShort rather than given a confident
// offset.
const MinDelayOverlap = 8

// DelayAmbiguityStrength is how strong a competing peak must be (in
// |correlation|) to count as an ambiguity, and DelayAmbiguityMargin is how
// close it may be to the best peak. Together they catch the repeated peaks of
// periodic material -- a tone or pulse train correlates equally well at lags
// separated by its period -- without flagging the lower shoulders of one
// sharp peak or accidental cross-alignments between sparse events.
const (
	DelayAmbiguityStrength = 0.9
	DelayAmbiguityMargin   = 0.05

	// ambiguitySkipRadius excludes the lags immediately around the best peak
	// from the rival search: those are the same peak's skirts for band-limited
	// signals, not a competing alignment.
	ambiguitySkipRadius = 2

	// maxDelayCandidates is how many distinct peaks DelayEstimate.Candidates
	// reports, strongest first.
	maxDelayCandidates = 5
)

// Structural errors returned by EstimateDelay and AlignDelay. Signal-level
// problems (silence, ambiguity, weak correlation, a boundary peak, too little
// material) are not errors: they come back in DelayEstimate.Status so a
// streaming caller can keep its previous alignment instead of failing.
var (
	// ErrDelayMaxDelay reports a negative search bound.
	ErrDelayMaxDelay = errors.New("analysis: MaxDelay must be non-negative")

	// ErrDelayEmpty reports that one of the channels has no samples.
	ErrDelayEmpty = errors.New("analysis: delay estimation needs two non-empty PCM channels")

	// ErrDelayNonFinite reports a NaN or +/-Inf sample, which is not valid PCM
	// and would poison every correlation sum.
	ErrDelayNonFinite = errors.New("analysis: delay estimation received a non-finite sample")
)

// DelayStatus classifies why an estimate is, or is not, safe to apply.
type DelayStatus int

const (
	// DelayOK is a trustworthy estimate: enough overlap, a strong unique peak
	// inside the search range.
	DelayOK DelayStatus = iota

	// DelaySilent means at least one channel is constant over every searched
	// overlap (digital silence or a pure DC offset), so no lag can be measured.
	DelaySilent

	// DelayAmbiguous means several near-equal strong peaks exist, typically the
	// period repeats of a periodic signal; the offset is not unique.
	DelayAmbiguous

	// DelayWeak means the best correlation is below MinDelayConfidence, so the
	// channels probably do not contain the same source.
	DelayWeak

	// DelayOutOfRange means the best peak sits on the +/-MaxDelay edge, so the
	// true delay may lie beyond the requested search range.
	DelayOutOfRange

	// DelayTooShort means the overlapping region at the best lag holds fewer
	// than MinDelayOverlap paired samples.
	DelayTooShort
)

// String names the status for logs and notes.
func (s DelayStatus) String() string {
	switch s {
	case DelayOK:
		return "ok"
	case DelaySilent:
		return "silent"
	case DelayAmbiguous:
		return "ambiguous"
	case DelayWeak:
		return "weak-correlation"
	case DelayOutOfRange:
		return "out-of-range"
	case DelayTooShort:
		return "too-short"
	default:
		return "unknown"
	}
}

// DelayOverlap is the pair of half-open intervals, one per channel, that share
// the same source material at the estimated Offset. The two intervals always
// have the same Length and satisfy BStart == AStart + Offset.
type DelayOverlap struct {
	AStart int `json:"aStart"`
	AEnd   int `json:"aEnd"`
	BStart int `json:"bStart"`
	BEnd   int `json:"bEnd"`
}

// Length is the number of aligned sample pairs in the overlap.
func (o DelayOverlap) Length() int {
	if o.AEnd <= o.AStart {
		return 0
	}
	return o.AEnd - o.AStart
}

// Crop returns the two overlapping regions as views into a and b. Index k of
// the returned slices is the same source instant in both channels (up to the
// estimated Gain and Polarity). It returns nil slices for an interval that does
// not fit the supplied channels rather than panicking.
func (o DelayOverlap) Crop(a, b []float64) (aOverlap, bOverlap []float64) {
	if o.AStart < 0 || o.AEnd > len(a) || o.AStart >= o.AEnd ||
		o.BStart < 0 || o.BEnd > len(b) || o.BStart >= o.BEnd {
		return nil, nil
	}
	return a[o.AStart:o.AEnd], b[o.BStart:o.BEnd]
}

// DelayCandidate is one correlation peak worth knowing about, used to expose
// the multi-peak ambiguity of periodic material.
type DelayCandidate struct {
	// Offset is the signed lag of B relative to A for this peak.
	Offset int `json:"offset"`

	// Confidence is the |Pearson correlation| at the peak, in [0,1].
	Confidence float64 `json:"confidence"`
}

// DelayEstimate is the result of a bounded delay search.
type DelayEstimate struct {
	// Offset is the signed delay of B relative to A in samples: B[t] matches
	// A[t-Offset]. Positive means B is later (right-shifted).
	Offset int `json:"offset"`

	// Confidence is the absolute centered Pearson correlation at Offset, in
	// [0,1]. It measures shared coherent material and is unchanged by a gain
	// factor or a polarity flip.
	Confidence float64 `json:"confidence"`

	// Correlation is the signed Pearson correlation at Offset; its sign is the
	// polarity relationship (see Polarity).
	Correlation float64 `json:"correlation"`

	// Polarity is +1 when the channels match in sign and -1 when B is the
	// polarity-flipped copy of A.
	Polarity int `json:"polarity"`

	// Gain is the least-squares amplitude ratio B/A over Overlap, always
	// non-negative. With Polarity -1 the signed ratio is -Gain. It is 0 when A
	// has no centered energy to fit against.
	Gain float64 `json:"gain"`

	// Overlap names the intervals to crop for sample alignment.
	Overlap DelayOverlap `json:"overlap"`

	// Status is the detailed verdict. Reliable is true exactly for DelayOK.
	Status DelayStatus `json:"status"`

	// Reliable reports whether Offset is safe to apply: enough overlap, a
	// strong unique peak inside the search range.
	Reliable bool `json:"reliable"`

	// Candidates lists the strongest distinct correlation peaks, strongest
	// first. For an ambiguous periodic pair the competing period repeats show
	// up here.
	Candidates []DelayCandidate `json:"candidates,omitempty"`

	// Notes is the human-readable explanation of a non-OK status, or any
	// diagnostic worth carrying with the result.
	Notes []string `json:"notes,omitempty"`
}

// Align crops a and b to Estimate.Overlap. The returned slices have equal
// length and are time-aligned; when Polarity is -1 the caller flips the second
// crop (or multiplies by Polarity*Gain) before summing them.
func (e *DelayEstimate) Align(a, b []float64) (aAligned, bAligned []float64) {
	if e == nil {
		return nil, nil
	}
	return e.Overlap.Crop(a, b)
}

// EstimateDelay searches offsets in [-MaxDelay, MaxDelay] for the shift that
// best aligns b with a.
//
// The metric is the centered Pearson correlation computed over the maximal
// overlap available at each lag, so every candidate is judged only on samples
// that actually have a counterpart in the other channel; padding and the
// non-overlapping ends of either recording never enter the comparison. Taking
// the absolute correlation for the peak makes the search invariant to a
// positive gain change and to a polarity flip, while the sign of the winning
// correlation reports the polarity.
//
// The search costs O((2*MaxDelay+1) * N) multiply-adds in the worst case, N
// being the overlap length; lags with no overlap do no inner work, and the
// bounded range is what keeps a recording-scale search practical.
//
// A negative MaxDelay, an empty channel or a non-finite sample is a caller
// error and returns a wrapped sentinel (ErrDelayMaxDelay, ErrDelayEmpty or
// ErrDelayNonFinite). Silence, periodic ambiguity, a weak match, a boundary
// peak or too little material are reported through the returned
// DelayEstimate.Status with Reliable false rather than an error.
func EstimateDelay(a, b []float64, maxDelay int) (*DelayEstimate, error) {
	if maxDelay < 0 {
		return nil, fmt.Errorf("%w: MaxDelay=%d", ErrDelayMaxDelay, maxDelay)
	}
	if len(a) == 0 || len(b) == 0 {
		return nil, ErrDelayEmpty
	}
	if i := firstNonFinite(a); i >= 0 {
		return nil, fmt.Errorf("%w: channel A sample %d", ErrDelayNonFinite, i)
	}
	if i := firstNonFinite(b); i >= 0 {
		return nil, fmt.Errorf("%w: channel B sample %d", ErrDelayNonFinite, i)
	}

	// One correlation value per searched lag, indexed by lag+MaxDelay. Invalid
	// lags (no overlap or zero variance) stay at zero with valid[pos] false.
	lagCount := 2*maxDelay + 1
	signed := make([]float64, lagCount)
	absolute := make([]float64, lagCount)
	valid := make([]bool, lagCount)

	bestPos := -1
	bestAbs := -1.0
	var best lagMoments

	for d := -maxDelay; d <= maxDelay; d++ {
		ov := overlapFor(len(a), len(b), d)
		if ov.Length() < 2 {
			continue
		}
		mom, ok := correlateLag(a, b, ov)
		if !ok {
			continue
		}
		r := clamp(mom.r, -1, 1)
		pos := d + maxDelay
		signed[pos] = r
		absolute[pos] = math.Abs(r)
		valid[pos] = true
		if absolute[pos] > bestAbs {
			bestAbs = absolute[pos]
			bestPos = pos
			best = mom
		}
	}

	est := &DelayEstimate{}
	if bestPos < 0 {
		// Every searched overlap had a constant side: the pair is silence or
		// DC-only, which carries no timing information.
		est.Status = DelaySilent
		est.Notes = append(est.Notes,
			"no varying signal was found in any overlapping region; the delay cannot be estimated from silence or a DC offset")
		return est, nil
	}

	offset := bestPos - maxDelay
	ov := overlapFor(len(a), len(b), offset)
	est.Offset = offset
	est.Overlap = ov
	est.Correlation = signed[bestPos]
	est.Confidence = bestAbs
	if est.Correlation < 0 {
		est.Polarity = -1
	} else {
		est.Polarity = 1
	}
	if best.varianceA > 0 {
		// Centered least-squares slope B/A over the overlap; the sign is
		// already carried by Polarity, so Gain stays non-negative. Both
		// moments are sums over the same pairs, so their ratio is the slope.
		est.Gain = math.Abs(best.centeredAB) / best.varianceA
	}
	est.Candidates = delayCandidates(maxDelay, absolute, valid)

	switch {
	case maxDelay > 0 && (offset == -maxDelay || offset == maxDelay):
		// A peak on the search edge may be a truncated view of a larger true
		// delay; applying it would silently clip the alignment.
		est.Status = DelayOutOfRange
		est.Notes = append(est.Notes, fmt.Sprintf(
			"best correlation is at the search bound offset %+d (MaxDelay=%d); the true delay may be larger, so widen MaxDelay",
			offset, maxDelay))
	case ov.Length() < MinDelayOverlap:
		est.Status = DelayTooShort
		est.Notes = append(est.Notes, fmt.Sprintf(
			"only %d paired samples overlap at offset %+d; at least %d are required for a stable estimate",
			ov.Length(), offset, MinDelayOverlap))
	case hasRivalPeak(offset, absolute, valid, maxDelay, bestAbs):
		est.Status = DelayAmbiguous
		est.Notes = append(est.Notes, ambiguityNote(offset, est.Candidates))
	case bestAbs < MinDelayConfidence:
		est.Status = DelayWeak
		est.Notes = append(est.Notes, fmt.Sprintf(
			"best |correlation| at offset %+d is %.3f, below the reliability floor %.2f; the channels may not share one source",
			offset, bestAbs, MinDelayConfidence))
	default:
		est.Status = DelayOK
		est.Reliable = true
	}
	return est, nil
}

// AlignDelay is the one-call alignment entry: it estimates the signed delay
// within maxDelay and returns the two channels cropped to the shared overlap.
// The crops have equal length and are index-aligned; inspect the returned
// estimate's Reliable and Polarity before folding them together. A structural
// input error is returned alongside nil crops; a signal-level failure still
// returns the best-effort crops for the reported Offset with Reliable false.
func AlignDelay(a, b []float64, maxDelay int) (*DelayEstimate, []float64, []float64, error) {
	est, err := EstimateDelay(a, b, maxDelay)
	if err != nil {
		return nil, nil, nil, err
	}
	ca, cb := est.Overlap.Crop(a, b)
	return est, ca, cb, nil
}

// overlapFor returns the maximal intervals in A and B whose samples are paired
// under B[t] ~= A[t-d]: A index i pairs with B index i+d. Impossible lags
// (|d| beyond the lengths) yield an empty/negative Length and are skipped by
// the caller.
func overlapFor(lenA, lenB, d int) DelayOverlap {
	aStart := max(0, -d)
	aEnd := min(lenA, lenB-d)
	return DelayOverlap{
		AStart: aStart,
		AEnd:   aEnd,
		BStart: aStart + d,
		BEnd:   aEnd + d,
	}
}

// lagMoments holds the centered Pearson ingredients for one lag window. The
// centered sums are accumulated with the Welford online update, which keeps a
// constant channel at exactly zero variance instead of letting a one-pass
// sum-of-squares cancellation leave a phantom residual for a large DC level.
type lagMoments struct {
	centeredAB float64 // sum of (x-meanX)(y-meanY)
	varianceA  float64 // sum of (x-meanX)^2
	varianceB  float64 // sum of (y-meanY)^2
	r          float64
}

// correlateLag accumulates the centered cross-products over the paired overlap
// with the Welford online update and returns the centered Pearson correlation.
// It returns ok false when either window is constant (zero centered variance),
// in which case the correlation is undefined rather than zero.
func correlateLag(a, b []float64, ov DelayOverlap) (lagMoments, bool) {
	var meanA, meanB, varA, varB, cross float64
	n := 0
	for k := range ov.Length() {
		x := a[ov.AStart+k]
		y := b[ov.BStart+k]
		n++

		// Welford update for both means and the cross-product. The cross term
		// uses x's deviation from its old mean and y's deviation from its new
		// mean, the online form of the centered covariance sum.
		dx := x - meanA
		meanA += dx / float64(n)
		dy := y - meanB
		meanB += dy / float64(n)

		cross += dx * (y - meanB)
		varA += dx * (x - meanA)
		varB += dy * (y - meanB)
	}
	if varA <= 0 || varB <= 0 {
		return lagMoments{}, false
	}
	r := cross / math.Sqrt(varA*varB)
	if math.IsNaN(r) || math.IsInf(r, 0) {
		return lagMoments{}, false
	}
	return lagMoments{centeredAB: cross, varianceA: varA, varianceB: varB, r: r}, true
}

// delayCandidates collects the local maxima of |correlation| over the search
// range and returns the strongest maxDelayCandidates, strongest first.
func delayCandidates(maxDelay int, absolute []float64, valid []bool) []DelayCandidate {
	var peaks []DelayCandidate
	for pos, strength := range absolute {
		if !valid[pos] {
			continue
		}
		if pos > 0 && valid[pos-1] && absolute[pos-1] > strength {
			continue
		}
		if pos+1 < len(absolute) && valid[pos+1] && absolute[pos+1] > strength {
			continue
		}
		peaks = append(peaks, DelayCandidate{Offset: pos - maxDelay, Confidence: strength})
	}
	sort.SliceStable(peaks, func(i, j int) bool {
		if peaks[i].Confidence != peaks[j].Confidence {
			return peaks[i].Confidence > peaks[j].Confidence
		}
		return peaks[i].Offset < peaks[j].Offset
	})
	if len(peaks) > maxDelayCandidates {
		peaks = peaks[:maxDelayCandidates]
	}
	return peaks
}

// hasRivalPeak reports whether a strong peak outside the best peak's immediate
// neighborhood is within DelayAmbiguityMargin of the best correlation. This is
// the multi-peak signature of periodic or repetitive material.
func hasRivalPeak(bestOffset int, absolute []float64, valid []bool, maxDelay int, bestAbs float64) bool {
	for pos, strength := range absolute {
		if !valid[pos] {
			continue
		}
		d := pos - maxDelay
		if absInt(d-bestOffset) <= ambiguitySkipRadius {
			continue
		}
		if strength >= DelayAmbiguityStrength && bestAbs-strength <= DelayAmbiguityMargin {
			return true
		}
	}
	return false
}

// ambiguityNote names the competing peaks so the report says exactly which
// offsets are indistinguishable.
func ambiguityNote(bestOffset int, candidates []DelayCandidate) string {
	var b strings.Builder
	fmt.Fprintf(&b, "correlation has several near-equal strong peaks (periodic or repetitive material); the best offset %+d is not unique; candidates:", bestOffset)
	for _, c := range candidates {
		if c.Confidence < DelayAmbiguityStrength {
			continue
		}
		fmt.Fprintf(&b, " %+d (%.4f)", c.Offset, c.Confidence)
	}
	return b.String()
}

// firstNonFinite returns the index of the first NaN or infinite sample, or -1
// when every sample is finite.
func firstNonFinite(x []float64) int {
	for i, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return i
		}
	}
	return -1
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
