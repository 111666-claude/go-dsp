package dsp

import (
	"errors"
	"math"
	"math/bits"
	"math/cmplx"
)

// MinimumPhaseTaps returns the minimum-phase equivalent of the real FIR taps:
// a fresh tap slice of the same length whose magnitude response approximates
// the original's on any frequency grid measured with Freqz, while the energy
// of a symmetric (linear-phase) tap set moves toward the first taps and the
// filter's delay shrinks accordingly. It is the counterpart of the linear-phase
// designs LowPassFIR and RaisedCosineFIR for the live playback case, where the
// exact linear phase of a symmetric kernel is worth more on paper than the
// delay it costs.
//
// The conversion is a spectral factorization of the magnitude response. For a
// polynomial whose roots are the filter's zeros, every root outside the unit
// circle is reflected to its reciprocal; the reflected roots rebuild the
// minimum-phase factor, which is the unique causal, stable factor with the same
// magnitude response up to one global gain. Zeros on the unit circle (a null
// such as DC for [1, -1]) are kept where they are, so the null survives.
// Leading zero taps are a pure delay and are dropped from the factor and the
// same number of zeros is appended at the end, so the returned slice still has
// len(taps) taps and the delayed energy moves to the front.
//
// The design arithmetic runs in float64 and the result is rounded to T once at
// the end, as in LowPassFIR. The gain is aligned with the original DC gain when
// DC is not itself a null, and with the tap energy otherwise, so the fixed
// vector [0.2, 0.6, 0.2] comes back as approximately
// [0.5236068, 0.4, 0.0763932] with DC gain 1 and the energy centroid moving
// from sample 1 to about 0.39.
//
// It returns an error, with a nil slice, for an empty tap set, any non-finite
// coefficient, an all-zero set (a spectrum that is identically zero has no
// factor to convert), or a polynomial whose factor cannot be produced and
// verified against the original response. A non-nil result always consists of
// finite values that pass an internal magnitude check on a dense grid; this is
// what keeps a numerical failure from being reported as a usable filter. The
// returned taps can be handed straight to NewFIRFilter or
// NewRealCoefFIRFilter.
func MinimumPhaseTaps[T Float](taps []T) ([]T, error) {
	if len(taps) == 0 {
		return nil, errors.New("dsp: minimum-phase conversion needs at least one tap")
	}
	h := make([]float64, len(taps))
	peak := 0.0
	for i, t := range taps {
		v := float64(t)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("dsp: minimum-phase conversion got a non-finite tap")
		}
		h[i] = v
		if a := math.Abs(v); a > peak {
			peak = a
		}
	}
	if peak == 0 {
		return nil, errors.New("dsp: minimum-phase conversion needs non-zero taps")
	}

	g, err := minimumPhaseFloat64(h)
	if err != nil {
		return nil, err
	}
	out := make([]T, len(g))
	for i, v := range g {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("dsp: minimum-phase conversion produced non-finite taps")
		}
		tv := T(v)
		if fv := float64(tv); math.IsNaN(fv) || math.IsInf(fv, 0) {
			return nil, errors.New("dsp: minimum-phase conversion overflows the coefficient width")
		}
		out[i] = tv
	}
	return out, nil
}

// MinimumPhase is MinimumPhaseTaps under the shorter name used when the
// conversion is the only operation in play.
func MinimumPhase[T Float](taps []T) ([]T, error) { return MinimumPhaseTaps(taps) }

// MinPhaseTaps is an alias for MinimumPhaseTaps, matching the common
// "min-phase" shorthand.
func MinPhaseTaps[T Float](taps []T) ([]T, error) { return MinimumPhaseTaps(taps) }

// MinimumPhaseFIR is MinimumPhaseTaps with the FIR suffix used by the filter
// design constructors.
func MinimumPhaseFIR[T Float](taps []T) ([]T, error) { return MinimumPhaseTaps(taps) }

// minimumPhaseFloat64 converts h in float64 and returns same-length taps in
// the original coefficient scale.
func minimumPhaseFloat64(h []float64) ([]float64, error) {
	n := len(h)
	peak := 0.0
	for _, v := range h {
		if a := math.Abs(v); a > peak {
			peak = a
		}
	}
	// Work at unit peak so the root and FFT arithmetic never sees the input's
	// scale; the result is scaled back before it leaves.
	hn := make([]float64, n)
	for i, v := range h {
		hn[i] = v / peak
	}

	first, last := -1, -1
	for i, v := range hn {
		if v != 0 {
			if first < 0 {
				first = i
			}
			last = i
		}
	}
	// peak != 0 guarantees a non-zero tap. Trimming the exact zero ends
	// removes a pure delay (leading zeros) and dead trailing taps before the
	// polynomial solve; the converted factor is later placed at the front of
	// the same-length result.
	core := hn[first : last+1]
	l := len(core)

	g := make([]float64, n)
	if l == 1 {
		// A single non-zero tap is a pure gain times a delay; the gain is the
		// whole filter and has no zeros to factor. Put it at the front and let
		// the trimmed delay become trailing zeros.
		g[0] = core[0] * peak
		return g, nil
	}

	grid := mpMinimumPhaseGrid(n)

	// Primary path: exact root reflection. Durand-Kerner is O(d^2) per
	// iteration, so use it only for degrees where that is comfortable; longer
	// kernels go straight to the FFT path.
	var best []float64
	bestErr := math.Inf(1)

	if l-1 <= minPhaseMaxRootDegree {
		if gp, ok := minPhaseByRoots(core); ok {
			cand := make([]float64, n)
			copy(cand[:l], gp)
			if e := mpCandidateError(hn, cand, grid); e < bestErr {
				best, bestErr = cand, e
			}
			if bestErr <= minPhaseRootGood {
				return mpScaleBack(best, peak), nil
			}
		}
	}

	// Fallback / cross-check path: the homomorphic cepstral factorization,
	// which needs no root solver and stays O(N log N) for long taps. Try two
	// padding lengths and keep the response-closest candidate.
	for _, m := range cepstrumLengths(n) {
		cand := minPhaseByCepstrum(hn, m)
		if !mpAllFiniteFloat(cand) {
			continue
		}
		if e := mpCandidateError(hn, cand, grid); e < bestErr {
			best, bestErr = cand, e
		}
		if bestErr <= minPhaseAccept {
			break
		}
	}

	if best == nil || !mpAllFiniteFloat(best) || bestErr > minPhaseAccept {
		return nil, errors.New("dsp: minimum-phase conversion could not verify a matching response")
	}
	return mpScaleBack(best, peak), nil
}

// Quality gates are relative to the original response's peak magnitude on the
// check grid. The root path is algebraically exact and normally lands near
// machine precision; the generous accept gate only rejects candidates whose
// magnitude response is materially wrong, which is what "no false usable
// result" means here.
const (
	minPhaseRootGood      = 1e-5
	minPhaseAccept        = 1e-2
	minPhaseMaxRootDegree = 512
	// minPhaseUnitBand is the relative modulus band around |r|=1 in which a
	// root is treated as a unit-circle zero and left in place.
	minPhaseUnitBand = 1e-12
)

func mpScaleBack(g []float64, scale float64) []float64 {
	out := make([]float64, len(g))
	for i, v := range g {
		out[i] = v * scale
	}
	return out
}

// mpMinimumPhaseGrid returns the number of frequency points used for the
// internal response check: dense enough to catch a wrong factor between grid
// bins for ordinary kernels, coarser for very long ones so the O(N*grid)
// direct evaluation stays cheap.
func mpMinimumPhaseGrid(n int) int {
	switch {
	case n > 65536:
		return 64
	case n > 4096:
		return 256
	default:
		return 1024
	}
}

// mpCandidateError returns max_i ||G(f_i)| - |H(f_i)|| / max_i |H(f_i)| on a
// grid of grid+1 frequencies from 0 to Nyquist.
func mpCandidateError(h, g []float64, grid int) float64 {
	peak, maxAbs := mpResponseErrorMetric(h, g, grid)
	if !(peak > 0) || math.IsNaN(maxAbs) {
		return math.Inf(1)
	}
	return maxAbs / peak
}

// mpResponseErrorMetric evaluates the magnitude responses of h and g on a grid
// of grid+1 frequencies from 0 to Nyquist and returns the original peak
// magnitude and the largest absolute magnitude difference.
func mpResponseErrorMetric(h, g []float64, grid int) (peak, maxAbs float64) {
	for i := 0; i <= grid; i++ {
		f := 0.5 * float64(i) / float64(grid)
		w := 2 * math.Pi * f
		hm := cmplx.Abs(polyAtExp(h, w))
		gm := cmplx.Abs(polyAtExp(g, w))
		if hm > peak {
			peak = hm
		}
		if d := math.Abs(hm - gm); d > maxAbs {
			maxAbs = d
		}
	}
	return peak, maxAbs
}

// minPhaseByRoots reflects every root of the core polynomial outside the unit
// circle to its reciprocal and rebuilds the same-length minimum-phase taps,
// gain-aligned to the core. core is the zero-trimmed, unit-peak-normalized
// tap slice with core[0] and core[len-1] non-zero.
func minPhaseByRoots(core []float64) ([]float64, bool) {
	d := len(core) - 1
	roots, ok := mpPolynomialRoots(core)
	if !ok || len(roots) != d {
		return nil, false
	}
	reflected := make([]complex128, d)
	for i, r := range roots {
		if !mpComplexFinite(r) {
			return nil, false
		}
		// Reflect only roots clearly outside the unit circle. A root whose
		// modulus rounds to 1+eps is a unit-circle null (a symmetric kernel's
		// Nyquist/DC zero included); reflecting one member of a conjugate
		// pair while its partner stays would break the real factor, and the
		// magnitude difference from keeping a root at 1+1e-12 is negligible.
		if cmplx.Abs(r) > 1+minPhaseUnitBand {
			reflected[i] = 1 / r
		} else {
			reflected[i] = r
		}
	}

	// Build Q(z) = prod (z - r') as descending complex coefficients, starting
	// from the monic polynomial 1 and multiplying by each (z - r').
	q := []complex128{1}
	for _, r := range reflected {
		next := make([]complex128, len(q)+1)
		for k, c := range q {
			next[k] += c       // z*c
			next[k+1] -= r * c // -r*c
		}
		q = next
	}
	if len(q) != len(core) {
		return nil, false
	}
	graw := make([]float64, len(core))
	imagMax := 0.0
	for i, c := range q {
		graw[i] = real(c)
		if a := math.Abs(imag(c)); a > imagMax {
			imagMax = a
		}
		if math.IsNaN(graw[i]) || math.IsInf(graw[i], 0) {
			return nil, false
		}
	}
	// A real polynomial's reflected roots stay in conjugate pairs, so a
	// trustworthy factor has only round-off imaginary coefficients. The root
	// solve is approximate for high-degree clustered polynomials, so this
	// check only rejects gross non-reality; the dense response check below is
	// the actual quality gate and decides whether the candidate is usable.
	scale := 0.0
	for _, v := range graw {
		scale += math.Abs(v)
	}
	if scale == 0 || math.IsInf(scale, 0) {
		return nil, false
	}
	if imagMax > 1e-4*scale {
		return nil, false
	}

	// Align the single global gain. At a non-null DC the DC sum fixes both
	// magnitude and sign; at a DC null (or a near-null below the cancellation
	// floor) match the tap energy, which the Parseval identity ties to the
	// magnitude-response scale for the reflected factor.
	dcH, dcG, sumAbsH, energyH, energyG := 0.0, 0.0, 0.0, 0.0, 0.0
	for _, v := range core {
		dcH += v
		sumAbsH += math.Abs(v)
		energyH += v * v
	}
	for _, v := range graw {
		dcG += v
		energyG += v * v
	}
	var k float64
	switch {
	case math.Abs(dcH) >= 1e-12*sumAbsH && math.Abs(dcG) > 1e-300:
		k = dcH / dcG
	case energyG > 0 && energyH > 0:
		k = math.Sqrt(energyH / energyG)
	default:
		return nil, false
	}
	if math.IsNaN(k) || math.IsInf(k, 0) {
		return nil, false
	}
	gp := make([]float64, len(core))
	for i, v := range graw {
		gp[i] = k * v
		if math.IsNaN(gp[i]) || math.IsInf(gp[i], 0) {
			return nil, false
		}
	}
	return gp, true
}

// mpPolynomialRoots returns the d complex roots of the real polynomial given in
// descending coefficient order a[0] z^d + a[1] z^(d-1) + ... + a[d], with
// a[0] != 0. It uses Durand-Kerner simultaneous iteration from roots spread
// on a Cauchy-radius circle, followed by a few Newton polish steps. It is a
// best-effort solver: clustered or wildly scaled roots can stall it, and the
// caller's response validation decides whether the result is usable.
func mpPolynomialRoots(a []float64) ([]complex128, bool) {
	d := len(a) - 1
	if d < 1 || a[0] == 0 || math.IsNaN(a[0]) || math.IsInf(a[0], 0) {
		return nil, false
	}
	c := make([]float64, len(a))
	for i, v := range a {
		c[i] = v / a[0] // monic: c[0] == 1
		if math.IsNaN(c[i]) || math.IsInf(c[i], 0) {
			return nil, false
		}
	}
	if d == 1 {
		return []complex128{complex(-c[1], 0)}, true
	}

	radius := 1.0
	for _, v := range c[1:] {
		radius += math.Abs(v) // Cauchy bound 1 + max|c_i|, here the looser sum
	}
	if !(radius > 0) || math.IsNaN(radius) || math.IsInf(radius, 0) {
		radius = 1
	}
	if radius > 1e100 {
		radius = 1e100
	}

	roots := make([]complex128, d)
	for i := range roots {
		angle := 2 * math.Pi * (float64(i) + 0.5) / float64(d)
		roots[i] = cmplx.Rect(radius, angle)
	}

	const maxIter = 1200
	for range maxIter {
		maxDelta := 0.0
		next := make([]complex128, d)
		for i := range roots {
			p := mpHornerMonic(c, roots[i])
			if !mpComplexFinite(p) {
				return nil, false
			}
			denom := complex(1, 0)
			for j := range roots {
				if j == i {
					continue
				}
				denom *= roots[i] - roots[j]
			}
			if denom == 0 {
				return nil, false
			}
			delta := p / denom
			if !mpComplexFinite(delta) {
				return nil, false
			}
			next[i] = roots[i] - delta
			if ad := cmplx.Abs(delta); ad > maxDelta {
				maxDelta = ad
			}
		}
		roots = next
		scale := 1.0
		for _, r := range roots {
			if ar := cmplx.Abs(r); ar > scale {
				scale = ar
			}
		}
		if maxDelta <= 1e-12*scale {
			break
		}
	}

	// Polish the DK estimates. Roots that DK left together are repeated or
	// tightly clustered zeros; ordinary Newton converges only linearly on a
	// multiple root, so group them, start from their mean, and use
	// multiplicity-corrected Newton z -= m*P/P', which restores quadratic
	// convergence. Each cluster member receives the polished root, so a true
	// repeated zero rebuilds the exact repeated factor.
	polished := make([]complex128, d)
	assigned := make([]bool, d)
	for i := range roots {
		if assigned[i] {
			continue
		}
		cluster := []int{i}
		assigned[i] = true
		for j := i + 1; j < d; j++ {
			if assigned[j] {
				continue
			}
			for _, k := range cluster {
				tol := 1e-5 * math.Max(1, cmplx.Abs(roots[k]))
				if cmplx.Abs(roots[j]-roots[k]) <= tol {
					cluster = append(cluster, j)
					assigned[j] = true
					break
				}
			}
		}
		m := float64(len(cluster))
		var mean complex128
		for _, k := range cluster {
			mean += roots[k]
		}
		z := mean / complex(m, 0)
		for range 40 {
			p, dp := mpHornerDerivMonic(c, z)
			if !mpComplexFinite(p) || !mpComplexFinite(dp) || dp == 0 {
				break
			}
			delta := complex(m, 0) * p / dp
			if !mpComplexFinite(delta) {
				break
			}
			z -= delta
			if cmplx.Abs(delta) <= 1e-15*math.Max(1, cmplx.Abs(z)) {
				break
			}
		}
		if !mpComplexFinite(z) {
			return nil, false
		}
		for _, k := range cluster {
			polished[k] = z
		}
	}
	return polished, true
}

// mpHornerMonic evaluates the monic polynomial with descending coefficients c
// (c[0] is the leading 1) at z.
func mpHornerMonic(c []float64, z complex128) complex128 {
	p := complex(c[0], 0)
	for _, v := range c[1:] {
		p = p*z + complex(v, 0)
	}
	return p
}

// mpHornerDerivMonic evaluates the polynomial and its derivative together by
// Horner, for the monic descending coefficients c.
func mpHornerDerivMonic(c []float64, z complex128) (p, dp complex128) {
	p = complex(c[0], 0)
	dp = 0
	for i := 1; i < len(c); i++ {
		dp = dp*z + p
		p = p*z + complex(c[i], 0)
	}
	return p, dp
}

// cepstrumLengths returns the FFT lengths the cepstral fallback tries, as
// powers of two. The smallest is the tap count rounded up: on a spectrum with
// exact unit-circle zeros a coarse grid keeps the null factor intact (the
// lifter degenerates toward the identity), while the generously padded
// lengths resolve ordinary kernels whose roots sit just inside the circle.
func cepstrumLengths(n int) []int {
	small := mpNextPow2Int(n)
	wide := mpNextPow2Int(max(256, 8*n))
	wider := mpNextPow2Int(max(wide, 32*n))
	out := []int{small}
	if wide != small {
		out = append(out, wide)
	}
	if wider != wide && wider != small {
		out = append(out, wider)
	}
	return out
}

// minPhaseByCepstrum performs the homomorphic minimum-phase factorization:
// take the log magnitude spectrum, its real cepstrum, lifter the cepstrum to
// its causal (minimum-phase) half, exponentiate the spectrum back and inverse
// transform. The first n samples of the M-point result are the same-length
// taps; generous padding makes the discarded tail negligible for kernels
// whose zeros are strictly inside the circle. The input h is unit-peak
// normalized and may contain leading zeros.
func minPhaseByCepstrum(h []float64, m int) []float64 {
	n := len(h)
	fft, err := NewFFT[complex128](m)
	if err != nil {
		return nil
	}
	spec := make([]complex128, m)
	for i := 0; i < n && i < m; i++ {
		spec[i] = complex(h[i], 0)
	}
	fft.Forward(spec, spec)

	half := m / 2
	mag := make([]float64, half+1)
	peakMag := 0.0
	for k := 0; k <= half; k++ {
		mag[k] = cmplx.Abs(spec[k])
		if mag[k] > peakMag {
			peakMag = mag[k]
		}
	}
	floor := 1e-12 * peakMag
	if floor <= 0 || math.IsNaN(floor) {
		floor = 1e-300
	}
	logMag := make([]complex128, m)
	for k := 0; k <= half; k++ {
		v := mag[k]
		if v < floor {
			v = floor
		}
		logMag[k] = complex(math.Log(v), 0)
	}
	for k := half + 1; k < m; k++ {
		logMag[k] = logMag[m-k] // conjugate-symmetric even log magnitude
	}

	cep := make([]complex128, m)
	fft.Inverse(cep, logMag)

	// Minimum-phase cepstrum projection: keep c[0], double the positive
	// quefrencies below the Nyquist bin, keep the Nyquist bin once, and zero
	// the negative (circularly upper-half) quefrencies.
	cmin := make([]complex128, m)
	cmin[0] = complex(real(cep[0]), 0)
	for k := 1; k < half; k++ {
		cmin[k] = complex(2*real(cep[k]), 0)
	}
	cmin[half] = complex(real(cep[half]), 0)

	logMin := make([]complex128, m)
	fft.Forward(logMin, cmin)
	minSpec := make([]complex128, m)
	for k := range logMin {
		minSpec[k] = cmplx.Exp(logMin[k])
		if !mpComplexFinite(minSpec[k]) {
			return nil
		}
	}
	gm := make([]complex128, m)
	fft.Inverse(gm, minSpec)

	g := make([]float64, n)
	for i := range g {
		g[i] = real(gm[i])
	}
	return g
}

func mpNextPow2Int(x int) int {
	if x <= 1 {
		return 1
	}
	return 1 << bits.Len(uint(x-1))
}

func mpAllFiniteFloat(x []float64) bool {
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func mpComplexFinite(z complex128) bool {
	return !math.IsNaN(real(z)) && !math.IsInf(real(z), 0) &&
		!math.IsNaN(imag(z)) && !math.IsInf(imag(z), 0)
}
