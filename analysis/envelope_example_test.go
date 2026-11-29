package analysis_test

import (
	"fmt"
	"math"
	"math/cmplx"

	"samuelks.com/dsp"
	"samuelks.com/dsp/analysis"
)

// A voiced frame is a buzz filtered by the vocal tract. Its FFT has a local
// maximum at every harmonic of the pitch -- here about sixty, above a floor
// thirty decibels down -- which is not what a formant analysis wants. The
// cepstral envelope of the same frame has one peak per resonance the tract
// imposed: two, at the frequencies the filters were built around, whatever the
// pitch.
func ExampleSpectralEnvelopeOf() {
	const rate = 16000.0
	const n = 2048
	const f0 = 156.25

	// A buzz at f0: an impulse train whose pulses vary a little in strength, as
	// a glottal pulse does, so the spectrum is a real comb rather than one with
	// exact nulls between the teeth.
	buzz := make([]float64, n)
	seed := uint64(1)
	period := int(math.Round(rate / f0))
	for i := range buzz {
		seed = seed*6364136223846793005 + 1442695040888963407
		if i%period == 0 {
			buzz[i] = 1 + 0.2*(float64(int64(seed>>11))/float64(int64(1)<<52)-1)
		}
	}

	// A tract with two formants, built from the biquads the package offers.
	formant1, _ := dsp.NewBiquadPeakingEQ[float64](rate, 600, 6, 18)
	formant2, _ := dsp.NewBiquadPeakingEQ[float64](rate, 1700, 8, 14)
	frame := make([]float64, n)
	formant1.Process(frame, buzz)
	formant2.Process(frame, frame)

	env, err := analysis.SpectralEnvelopeOf(frame, rate, analysis.EnvelopeOptions{})
	if err != nil {
		panic(err)
	}

	// The raw spectrum's local maxima thirty decibels below its peak, for
	// comparison: those are the harmonics.
	spec := make([]complex128, n)
	fft, _ := dsp.NewFFT[complex128](n)
	fft.ForwardReal(spec, frame)
	var top float64
	for k := 0; k <= n/2; k++ {
		top = math.Max(top, cmplx.Abs(spec[k]))
	}
	floor := top * math.Pow(10, -30.0/20)
	var harmonics int
	for k := 1; k < n/2; k++ {
		a, b, c := cmplx.Abs(spec[k-1]), cmplx.Abs(spec[k]), cmplx.Abs(spec[k+1])
		if b > a && b > c && b > floor {
			harmonics++
		}
	}

	fmt.Printf("%d spectral peaks, %d envelope peaks\n", harmonics, len(env.Peaks))
	for i := range env.Peaks {
		fmt.Printf("formant at %.0f Hz\n", math.Round(env.PeakHz(i)))
	}
	// Output:
	// 59 spectral peaks, 2 envelope peaks
	// formant at 602 Hz
	// formant at 1703 Hz
}
