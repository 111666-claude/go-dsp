package dtmf_test

import (
	"fmt"
	"math"

	"samuelks.com/dsp/dtmf"
)

// ExampleEventDecoder synthesizes a long press of 5, a short silence and a
// second press of 5, then shows the EventDecoder reporting them as two events
// with stream-sample boundaries rather than as a stream of per-block digits.
func ExampleEventDecoder() {
	const (
		rate       = 8000
		press1     = 2000
		gap        = 400
		press2     = 1200
		minPress   = 200
		minRelease = 300 // shorter than the gap, so the presses stay separate
	)
	key5 := func(i int) float32 {
		t := float64(i) / rate
		return float32(math.Sin(2*math.Pi*770*t) + math.Sin(2*math.Pi*1336*t))
	}
	src := make([]float32, press1+gap+press2)
	for i := range press1 {
		src[i] = key5(i)
	}
	for i := press1 + gap; i < len(src); i++ {
		src[i] = key5(i)
	}

	dec, err := dtmf.NewStandardEventDecoder[float32](rate, dtmf.EventConfig{
		MinPressDuration:   minPress,
		MinReleaseDuration: minRelease,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	events := append(dec.Feed(src), dec.Flush()...)

	fmt.Println(len(events), "events")
	for _, ev := range events {
		fmt.Printf("%c [%d %d)\n", dtmf.Key(ev.Key), ev.Start, ev.End)
	}
	// Output:
	// 2 events
	// 5 [0 2092)
	// 5 [2346 3571)
}
