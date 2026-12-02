package dsp

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
)

// NoiseGainConfig sets the spectral gain law a SpectralDenoiser applies to the
// bins measured from a NoiseProfile. Every gain is a real factor in
// [MaxGainFloor, 1]: the denoiser never amplifies and its suppression is
// bounded by MaxAttenuationDB, so a band at the noise floor is cut but never
// simply erased (which would pump musical noise).
type NoiseGainConfig struct {
	// MaxAttenuationDB is the deepest cut a bin may receive, as a positive
	// number of decibels. The gain floor is 10^(-MaxAttenuationDB/20); zero
	// selects the default 24 dB.
	MaxAttenuationDB float64

	// NoiseMarginDB inflates the estimated floor before subtraction, so a
	// stable hum band is pushed below the measured clip rather than just
	// matched. Zero selects the default 3 dB. It must be finite and not
	// negative.
	NoiseMarginDB float64

	// OverSubtract is the factor alpha on the noise power in spectral
	// subtraction, clean = max(|Y|^2 - alpha*|N|^2, floor^2*|Y|^2). Values
	// around 1..2 suit a steady air-conditioner bed; larger removes more but
	// costs musical detail. Zero selects the default 1.5.
	OverSubtract float64

	// Smoothing is the one-pole coefficient on the previous frame's gain for
	// each bin: g[t] = Smoothing*g[t-1] + (1-Smoothing)*gRaw[t]. Higher values
	// smooth harder and reduce frame-to-frame musical noise; zero applies
	// each frame's gain immediately. A gain that jumps up (a newly prominent
	// bin, typically a transient) is followed immediately instead of through
	// the smoother, so strong attacks are not held back. It must be in
	// [0, 1).
	Smoothing float64
}

// DefaultNoiseGainConfig returns the gain settings used when a caller does not
// tune the denoiser: a 24 dB suppression bound, a 3 dB floor margin, 1.5x
// over-subtraction and light frame-to-frame gain smoothing.
func DefaultNoiseGainConfig() NoiseGainConfig {
	return NoiseGainConfig{
		MaxAttenuationDB: 24,
		NoiseMarginDB:    3,
		OverSubtract:     1.5,
		Smoothing:        0.3,
	}
}

// withDefaults fills the zero-valued tuning fields with the defaults.
// Smoothing is intentionally left alone: zero is the valid "no smoothing"
// setting.
func (g NoiseGainConfig) withDefaults() NoiseGainConfig {
	d := DefaultNoiseGainConfig()
	if g.MaxAttenuationDB == 0 {
		g.MaxAttenuationDB = d.MaxAttenuationDB
	}
	if g.NoiseMarginDB == 0 {
		g.NoiseMarginDB = d.NoiseMarginDB
	}
	if g.OverSubtract == 0 {
		g.OverSubtract = d.OverSubtract
	}
	return g
}

// check validates the resolved gain settings.
func (g NoiseGainConfig) check() error {
	switch {
	case !finiteFloat(g.MaxAttenuationDB) || g.MaxAttenuationDB < 0 || g.MaxAttenuationDB > 200:
		return errors.New("dsp: noise reduction MaxAttenuationDB must be finite and in [0, 200]")
	case !finiteFloat(g.NoiseMarginDB) || g.NoiseMarginDB < 0 || g.NoiseMarginDB > 60:
		return errors.New("dsp: noise reduction NoiseMarginDB must be finite and in [0, 60]")
	case !finiteFloat(g.OverSubtract) || g.OverSubtract < 0 || g.OverSubtract > 10:
		return errors.New("dsp: noise reduction OverSubtract must be finite and in [0, 10]")
	case !finiteFloat(g.Smoothing) || g.Smoothing < 0 || g.Smoothing >= 1:
		return errors.New("dsp: noise reduction Smoothing must be in [0, 1)")
	}
	return nil
}

// NoiseReduceConfig configures the frame geometry shared by noise profiling
// and the one-shot Denoise entry. The gain fields are used by Denoise;
// EstimateNoiseProfile only reads the frame fields.
type NoiseReduceConfig struct {
	// FrameSize is the FFT and analysis-frame length in samples. It must be a
	// power of two in [64, 65536]. Zero selects a frame covering about
	// 40 ms at the sample rate passed to the entry, rounded to a power of
	// two and clamped to [256, 8192].
	FrameSize int

	// Hop is the frame advance in samples. Zero selects FrameSize/2 (50%
	// overlap), the standard for weighted overlap-add. It must be in
	// [1, FrameSize].
	Hop int

	// Window fills each analysis (and synthesis) frame. Nil selects a Kaiser
	// window at beta 8, whose nonzero endpoints keep the stream edges
	// well-conditioned and whose sidelobes are around -60 dB. A custom
	// window with zero endpoints (for example HannWindow) leaves the very
	// first and last sample unrecoverable through the edge normalization.
	Window func(dst []float64)

	// NoiseGainConfig sets the spectral gain law. The zero value takes the
	// defaults field by field, except Smoothing zero means no smoothing.
	NoiseGainConfig
}

// noiseDefaultBeta is the default Kaiser shape: roughly -60 dB sidelobes with
// endpoints near 2e-3, so edge normalization stays in float64 range.
const noiseDefaultBeta = 8.0

type noiseFrameConfig struct {
	n    int
	h    int
	win  []float64
	gain NoiseGainConfig
}

// resolve validates the frame geometry for rate and builds the window.
func (c NoiseReduceConfig) resolve(rate float64) (noiseFrameConfig, error) {
	if math.IsNaN(rate) || math.IsInf(rate, 0) || rate <= 0 {
		return noiseFrameConfig{}, fmt.Errorf("dsp: noise reduction sample rate must be positive and finite, got %v", rate)
	}
	n := c.FrameSize
	if n == 0 {
		n = noiseAutoFrameSize(rate)
	}
	if n < 64 || n > 1<<16 || n&(n-1) != 0 {
		return noiseFrameConfig{}, fmt.Errorf("dsp: NoiseReduceConfig FrameSize must be a power of two in [64, 65536], got %d", c.FrameSize)
	}
	h := c.Hop
	if h == 0 {
		h = n / 2
	}
	if h < 1 || h > n {
		return noiseFrameConfig{}, fmt.Errorf("dsp: NoiseReduceConfig Hop must be in [1, FrameSize], got %d with FrameSize %d", c.Hop, n)
	}
	win := make([]float64, n)
	if c.Window != nil {
		c.Window(win)
	} else {
		KaiserWindow(win, noiseDefaultBeta)
	}
	for i, v := range win {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return noiseFrameConfig{}, fmt.Errorf("dsp: noise reduction window sample %d is not finite", i)
		}
	}
	gain := c.withDefaults()
	if err := gain.check(); err != nil {
		return noiseFrameConfig{}, err
	}
	return noiseFrameConfig{n: n, h: h, win: win, gain: gain}, nil
}

// noiseAutoFrameSize picks the power-of-two frame nearest a 40 ms window at
// rate, clamped to the usable range. It is the local counterpart of
// analysis.FrameSize with the denoiser's longer, hum-resolving target.
func noiseAutoFrameSize(rate float64) int {
	target := rate * 0.04
	size := 1
	for float64(size)*2 <= target {
		size <<= 1
	}
	if target/float64(size) > float64(size*2)/target {
		size <<= 1
	}
	return min(max(size, 256), 1<<13)
}

// NoiseProfile is the per-bin noise floor estimated from an independent
// noise-only clip. A profile is tied to the frame geometry it was measured
// with and can drive any number of SpectralDenoisers and DenoiseProfile calls,
// including recordings at the same sample rate.
type NoiseProfile struct {
	// Rate is the sample rate in Hz the noise clip was recorded at.
	Rate float64

	// FrameSize is the transform length in samples shared with the denoiser.
	FrameSize int

	// Hop is the frame advance in samples shared with the denoiser.
	Hop int

	// Frames is the number of analysis frames averaged into the floor.
	Frames int

	// NoisePower[k] is the mean squared raw FFT magnitude of one-sided bin k
	// over the noise frames, in exactly the scaling the denoiser's transform
	// uses (the window is applied before the FFT and nothing is scaled).
	// Its length is FrameSize/2+1; bin k corresponds to k*Rate/FrameSize Hz.
	NoisePower []float64

	// win is the analysis/synthesis window the profile was measured with.
	win []float64
}

// validate checks that a profile was built by EstimateNoiseProfile (or is at
// least internally consistent).
func (p *NoiseProfile) validate() error {
	if p == nil {
		return errors.New("dsp: noise reduction needs a non-nil NoiseProfile")
	}
	if p.FrameSize < 64 || p.FrameSize > 1<<16 || p.FrameSize&(p.FrameSize-1) != 0 {
		return fmt.Errorf("dsp: NoiseProfile FrameSize %d is not a supported power of two", p.FrameSize)
	}
	if p.Hop < 1 || p.Hop > p.FrameSize {
		return fmt.Errorf("dsp: NoiseProfile Hop %d is outside [1, %d]", p.Hop, p.FrameSize)
	}
	if len(p.NoisePower) != p.FrameSize/2+1 {
		return fmt.Errorf("dsp: NoiseProfile has %d noise bins, want %d", len(p.NoisePower), p.FrameSize/2+1)
	}
	if len(p.win) != p.FrameSize {
		return errors.New("dsp: NoiseProfile is missing its window; build it with EstimateNoiseProfile")
	}
	for _, v := range p.NoisePower {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return errors.New("dsp: NoiseProfile NoisePower contains an invalid value")
		}
	}
	return nil
}

// EstimateNoiseProfile measures the per-band floor of an independent
// noise-only clip at rate Hz using cfg's frame geometry. The clip is cut into
// the same overlapping frames the denoiser uses, windowed and transformed, and
// each one-sided bin's power is averaged over all complete frames.
//
// The noise clip must be non-empty, finite and at least one FrameSize long; a
// shorter training clip, non-finite samples or an invalid configuration are
// explicit errors. A silent noise clip is accepted: its floor is zero and a
// denoiser built from it leaves the signal essentially untouched.
func EstimateNoiseProfile[T Float](noise []T, rate float64, cfg NoiseReduceConfig) (*NoiseProfile, error) {
	rc, err := cfg.resolve(rate)
	if err != nil {
		return nil, err
	}
	if len(noise) == 0 {
		return nil, errors.New("dsp: EstimateNoiseProfile needs a non-empty noise clip")
	}
	if i := firstNonFinite(noise); i >= 0 {
		return nil, fmt.Errorf("dsp: noise clip has a non-finite sample at index %d", i)
	}
	if len(noise) < rc.n {
		return nil, fmt.Errorf("dsp: noise clip is %d samples but the frame is %d; provide at least one full frame", len(noise), rc.n)
	}

	nf := toFloat64(noise)
	p := &NoiseProfile{
		Rate:       rate,
		FrameSize:  rc.n,
		Hop:        rc.h,
		NoisePower: make([]float64, rc.n/2+1),
		win:        rc.win,
	}
	f, err := NewFFT[complex128](rc.n)
	if err != nil {
		return nil, err
	}
	spec := make([]complex128, rc.n)
	wf := make([]float64, rc.n)

	// Frame grid anchored at sample zero and advanced by Hop, exactly the
	// grid the streaming engine walks, so a profile bin and a processing
	// frame's bin are the same measurement.
	frames := 0
	for start := 0; start+rc.n <= len(nf); start += rc.h {
		for i := range rc.n {
			wf[i] = nf[start+i] * rc.win[i]
		}
		f.ForwardReal(spec, wf)
		for k := range p.NoisePower {
			m := cmplx.Abs(spec[k])
			p.NoisePower[k] += m * m
		}
		frames++
	}
	if frames == 0 {
		return nil, fmt.Errorf("dsp: noise clip of %d samples yields no %d-point frame", len(noise), rc.n)
	}
	for k := range p.NoisePower {
		p.NoisePower[k] /= float64(frames)
	}
	p.Frames = frames
	return p, nil
}

// Denoise cleans the mono PCM x with the spectral floor measured from the
// independent noise clip, both at rate Hz, and returns a slice of exactly
// len(x) samples. It is the whole-recording entry; processing x through a
// SpectralDenoiser built from the returned profile in any block sizes and
// Flush yields the same samples (see TestSpectralDenoiserBlockEquivalence).
//
// Invalid input (a nil or too-short noise clip, non-finite samples, a bad
// rate or configuration) is returned as an error; the FFT and STFT code is
// untouched by this processor.
func Denoise[T Float](x, noise []T, rate float64, cfg NoiseReduceConfig) ([]T, error) {
	p, err := EstimateNoiseProfile(noise, rate, cfg)
	if err != nil {
		return nil, err
	}
	return DenoiseProfile(x, p, cfg.NoiseGainConfig)
}

// DenoiseProfile cleans x against an already estimated profile with the given
// gain settings. It returns exactly len(x) samples and validates x and the
// gain configuration before touching the transform.
func DenoiseProfile[T Float](x []T, p *NoiseProfile, gain NoiseGainConfig) ([]T, error) {
	g := gain.withDefaults()
	if err := g.check(); err != nil {
		return nil, err
	}
	if err := p.validate(); err != nil {
		return nil, err
	}
	if len(x) == 0 {
		return nil, errors.New("dsp: DenoiseProfile needs a non-empty signal")
	}
	if i := firstNonFinite(x); i >= 0 {
		return nil, fmt.Errorf("dsp: signal has a non-finite sample at index %d", i)
	}
	f, err := NewFFT[complex128](p.FrameSize)
	if err != nil {
		return nil, err
	}
	e := newNoiseEngine(p, g, f)
	e.push(toFloat64(x))
	e.flush()
	if len(e.out) != len(x) {
		return nil, fmt.Errorf("dsp: spectral denoiser produced %d samples for %d input", len(e.out), len(x))
	}
	return fromFloat64[T](e.out), nil
}

// SpectralDenoiser is the streaming form of DenoiseProfile: a noise profile is
// fixed at construction and the recording is fed a block at a time. The frame
// grid is anchored at the first sample of the stream and advances by Hop per
// frame, and the weighted overlap-add output is normalized by the window
// overlap envelope, so the concatenated output of Process calls plus Flush is
// identical to a whole-signal DenoiseProfile pass for every block size and
// there is no block-boundary seam. Not safe for concurrent use.
//
// Process writes every output sample the frame pipeline has finalized since
// the previous call into dst and returns that count; the count can be zero on
// early calls that have not completed a frame and can exceed len(src) when one
// chunk completes several frames. Size dst by OutputLen(len(src)); samples
// still held by the pipeline come out of later Process calls or Flush.
type SpectralDenoiser[T Float] struct {
	p   *NoiseProfile
	g   NoiseGainConfig
	fft *FFT[complex128]
	eng *noiseEngine

	fed       int64 // samples consumed
	delivered int64 // samples copied to callers
}

// NewSpectralDenoiser returns a streaming denoiser for p and gain. The sample
// type cannot be inferred and has to be given, as in
// NewSpectralDenoiser[float64](profile, dsp.DefaultNoiseGainConfig()).
func NewSpectralDenoiser[T Float](p *NoiseProfile, gain NoiseGainConfig) (*SpectralDenoiser[T], error) {
	g := gain.withDefaults()
	if err := g.check(); err != nil {
		return nil, err
	}
	if err := p.validate(); err != nil {
		return nil, err
	}
	f, err := NewFFT[complex128](p.FrameSize)
	if err != nil {
		return nil, err
	}
	d := &SpectralDenoiser[T]{p: p, g: g, fft: f}
	d.eng = newNoiseEngine(p, g, f)
	return d, nil
}

// Config returns the resolved gain settings in use.
func (d *SpectralDenoiser[T]) Config() NoiseGainConfig { return d.g }

// Profile returns the profile the denoiser was built from.
func (d *SpectralDenoiser[T]) Profile() *NoiseProfile { return d.p }

// FrameSize returns the transform length in samples.
func (d *SpectralDenoiser[T]) FrameSize() int { return d.p.FrameSize }

// OutputLen is an upper bound on the number of samples a Process call with
// inputs new samples can write: the new samples plus at most one frame of
// backlog the carried-over framing releases. Process returns the smaller
// number actually finalized.
func (d *SpectralDenoiser[T]) OutputLen(inputs int) int {
	return inputs + d.p.FrameSize
}

// FlushLen returns how many samples the next Flush writes: the input samples
// not yet delivered. Call it after the final Process to size Flush's dst.
func (d *SpectralDenoiser[T]) FlushLen() int {
	return int(d.fed - d.delivered)
}

// Process feeds src to the frame pipeline and writes all finalized output
// samples to dst, returning the number written. It panics if dst is shorter
// than the finalized count (size it with OutputLen) or if src contains a
// non-finite sample, which is the streaming equivalent of the error the
// one-shot entries return. All of src is consumed into the framing buffers
// before dst is written.
func (d *SpectralDenoiser[T]) Process(dst, src []T) int {
	for i, v := range src {
		if !finiteFloat(float64(v)) {
			panic(fmt.Sprintf("dsp: SpectralDenoiser: non-finite sample at stream index %d", d.fed+int64(i)))
		}
	}
	d.fed += int64(len(src))
	d.eng.push(toFloat64(src))
	n := len(d.eng.out)
	checkDst("SpectralDenoiser", len(dst), n)
	writeSamples(dst, d.eng.out)
	d.eng.out = d.eng.out[:0]
	d.delivered += int64(n)
	return n
}

// Flush finishes the tail frame (zero-padding the short final frame), writes
// every remaining output sample to dst and returns the count. dst must hold at
// least FlushLen samples. After Flush the denoiser is empty but keeps its
// position; Reset restarts the stream.
func (d *SpectralDenoiser[T]) Flush(dst []T) int {
	d.eng.flush()
	n := len(d.eng.out)
	checkDst("SpectralDenoiser.Flush", len(dst), n)
	writeSamples(dst, d.eng.out)
	d.eng.out = d.eng.out[:0]
	d.delivered += int64(n)
	return n
}

// Reset returns the denoiser to the state NewSpectralDenoiser left it in:
// empty framing and overlap buffers, gain smoothing at its initial state and
// zero stream counters. The profile and gain settings are kept.
func (d *SpectralDenoiser[T]) Reset() {
	d.eng = newNoiseEngine(d.p, d.g, d.fft)
	d.fed = 0
	d.delivered = 0
}

// writeSamples converts float64 engine output into a generic sample slice.
func writeSamples[T Float](dst []T, src []float64) {
	switch out := any(dst).(type) {
	case []float64:
		copy(out, src)
	case []float32:
		for i, v := range src {
			out[i] = float32(v)
		}
	}
}

// toFloat64 widens a real sample slice to float64. The values are exact for
// float32.
func toFloat64[T Float](src []T) []float64 {
	out := make([]float64, len(src))
	switch s := any(src).(type) {
	case []float64:
		copy(out, s)
	case []float32:
		for i, v := range s {
			out[i] = float64(v)
		}
	}
	return out
}

// fromFloat64 narrows float64 output to the sample width.
func fromFloat64[T Float](src []float64) []T {
	out := make([]T, len(src))
	writeSamples(out, src)
	return out
}

// firstNonFinite returns the index of the first NaN/Inf sample, or -1.
func firstNonFinite[T Float](x []T) int {
	for i, v := range x {
		if !finiteFloat(float64(v)) {
			return i
		}
	}
	return -1
}

func finiteFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// noiseEngine is the width-independent STFT spectral-gain pipeline. It walks
// one continuous sample stream on a fixed frame grid and produces normalized
// overlap-add output; chunk boundaries never enter its arithmetic.
type noiseEngine struct {
	p      *NoiseProfile
	g      NoiseGainConfig
	fft    *FFT[complex128]
	n, h   int
	win    []float64
	npow   []float64
	gmin   float64
	margin float64
	alpha  float64
	smooth float64

	ring  []float64 // carried samples of the current frame
	have  int       // valid samples in ring
	start int64     // absolute stream index of ring[0]

	acc     []float64 // overlap-add accumulator, length n
	norm    []float64 // overlap envelope accumulator
	olaBase int64     // absolute index of acc[0]

	spec  []complex128 // FFT spectrum / inverse workspace
	frame []float64    // windowed analysis frame

	gs    []float64 // smoothed gain per one-sided bin
	gInit bool

	out     []float64 // finalized samples waiting to be taken
	flushed bool
}

func newNoiseEngine(p *NoiseProfile, g NoiseGainConfig, f *FFT[complex128]) *noiseEngine {
	e := &noiseEngine{
		p:      p,
		g:      g,
		fft:    f,
		n:      p.FrameSize,
		h:      p.Hop,
		win:    p.win,
		npow:   p.NoisePower,
		gmin:   math.Pow(10, -g.MaxAttenuationDB/20),
		margin: math.Pow(10, g.NoiseMarginDB/20),
		alpha:  g.OverSubtract,
		smooth: g.Smoothing,
		ring:   make([]float64, p.FrameSize),
		acc:    make([]float64, p.FrameSize),
		norm:   make([]float64, p.FrameSize),
		spec:   make([]complex128, p.FrameSize),
		frame:  make([]float64, p.FrameSize),
		gs:     make([]float64, p.FrameSize/2+1),
	}
	return e
}

// push ingests samples and runs every frame the fixed grid completes.
func (e *noiseEngine) push(x []float64) {
	for len(x) > 0 {
		k := copy(e.ring[e.have:e.n], x)
		e.have += k
		x = x[k:]
		if e.have < e.n {
			return
		}
		e.processFrame()
		// Slide the framing window by Hop: the carried tail becomes the head
		// of the next frame, anchored at start+h.
		copy(e.ring, e.ring[e.h:e.n])
		e.have = e.n - e.h
		e.start += int64(e.h)
	}
}

// flush processes the short final frame with zero padding and releases the
// remaining output positions. It is called once.
func (e *noiseEngine) flush() {
	if e.flushed {
		return
	}
	e.flushed = true
	for i := range e.n {
		if i < e.have {
			e.frame[i] = e.ring[i] * e.win[i]
		} else {
			e.frame[i] = 0
		}
	}
	e.transformAndAdd()
	for j := range e.have {
		e.out = append(e.out, e.normalized(j))
	}
}

// processFrame handles one complete frame in ring[0:n], whose absolute start
// equals olaBase.
func (e *noiseEngine) processFrame() {
	for i := range e.n {
		e.frame[i] = e.ring[i] * e.win[i]
	}
	e.transformAndAdd()
	// The H positions starting at this frame's grid start have their full
	// contribution set: no later frame starts inside [base, base+h).
	for j := range e.h {
		e.out = append(e.out, e.normalized(j))
	}
	// Roll the overlap buffers by Hop so index 0 again anchors the next
	// frame's start. The vacated tail slots are cleared so the next frame's
	// additions never meet stale values.
	copy(e.acc, e.acc[e.h:])
	clear(e.acc[e.n-e.h:])
	copy(e.norm, e.norm[e.h:])
	clear(e.norm[e.n-e.h:])
	e.olaBase += int64(e.h)
}

// transformAndAdd runs the FFT, applies the per-bin gain law, inverse
// transforms and adds the synthesis-windowed frame into the overlap buffers.
func (e *noiseEngine) transformAndAdd() {
	e.fft.ForwardReal(e.spec, e.frame)
	e.applyGains()
	e.fft.Inverse(e.spec, e.spec)
	for m := range e.n {
		z := e.win[m] * real(e.spec[m])
		e.acc[m] += z
		e.norm[m] += e.win[m] * e.win[m]
	}
}

// normalized returns the overlap-normalized output at accumulator index j,
// guarding a zero envelope (a window endpoint the frame never covers).
func (e *noiseEngine) normalized(j int) float64 {
	if e.norm[j] <= 1e-300 {
		return 0
	}
	y := e.acc[j] / e.norm[j]
	if !finiteFloat(y) {
		return 0
	}
	return y
}

// applyGains computes the bounded spectral gain for every one-sided bin,
// smooths it across frames with the transient-friendly asymmetric follow, and
// applies the same real gain to the conjugate mirror so the inverse stays
// real.
func (e *noiseEngine) applyGains() {
	half := e.n / 2
	if !e.gInit {
		for k := 0; k <= half; k++ {
			e.gs[k] = e.rawGain(k)
		}
		e.gInit = true
	} else {
		for k := 0; k <= half; k++ {
			g := e.rawGain(k)
			if g >= e.gs[k] {
				// A newly prominent bin (a transient attack, or a tone that
				// appears) passes immediately instead of being smoothed in.
				e.gs[k] = g
			} else {
				e.gs[k] = e.smooth*e.gs[k] + (1-e.smooth)*g
				if e.gs[k] < e.gmin {
					e.gs[k] = e.gmin
				}
			}
		}
	}
	for k := 0; k <= half; k++ {
		g := complex(e.gs[k], 0)
		e.spec[k] *= g
		if k > 0 && k < half {
			e.spec[e.n-k] *= g
		}
	}
}

// rawGain is the bounded spectral-subtraction / Wiener-ish gain for bin k of the
// current frame, in [gmin, 1].
func (e *noiseEngine) rawGain(k int) float64 {
	y := cmplx.Abs(e.spec[k])
	if y == 0 {
		// An empty bin has nothing to shape; its spectrum is zero regardless.
		return 1
	}
	noiseMag := math.Sqrt(e.npow[k]) * e.margin
	powY := y * y
	sub := powY - e.alpha*noiseMag*noiseMag
	floor := e.gmin * e.gmin * powY
	if sub < floor {
		sub = floor
	}
	g := math.Sqrt(sub) / y
	if !finiteFloat(g) {
		return e.gmin
	}
	return min(max(g, e.gmin), 1)
}
