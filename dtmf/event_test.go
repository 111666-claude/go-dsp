package dtmf

import (
	"math"
	"testing"
)

const (
	eventRate      = 8000
	eventBlockSize = 205

	// Key numbers on the standard keypad, row*4 + col.
	numKey1 = 0
	numKey5 = 5
)

// dtmfTone returns a sample function for the key made of the two given
// frequencies, both at the same level.
func dtmfTone(lowFreq, highFreq float64) func(int) float32 {
	return func(i int) float32 {
		t := float64(i) / eventRate
		return float32(math.Sin(2*math.Pi*lowFreq*t) + math.Sin(2*math.Pi*highFreq*t))
	}
}

// collect feeds an EventDecoder built with config over the stream, cut into
// chunks of chunk samples, flushes it and returns every event.
func collect(t *testing.T, src []float32, chunk int, config EventConfig) []Event {
	t.Helper()
	ed, err := NewStandardEventDecoder[float32](eventRate, config)
	if err != nil {
		t.Fatal(err)
	}
	var events []Event
	for off := 0; off < len(src); off += chunk {
		events = append(events, ed.Feed(src[off:min(off+chunk, len(src))])...)
	}
	events = append(events, ed.Flush()...)
	return events
}

// assertNear marks a test failure when got is more than tol away from want.
func assertNear(t *testing.T, name string, got, want, tol int) {
	t.Helper()
	if got < want-tol || got > want+tol {
		t.Errorf("%s = %d, want %d ± %d", name, got, want, tol)
	}
}

// TestEventTwoPresses is the headline case: a long press of 5, a short
// silence and another press of 5 must come out as two events whose edges
// track the two tone spans, with every event carrying a high confidence.
func TestEventTwoPresses(t *testing.T) {
	const (
		press1           = 2000
		gap              = 400
		press2           = 1200
		minPress         = 200
		minRelease       = 300 // below the gap, so the presses stay separate
		tol              = eventBlockSize
		secondPressStart = press1 + gap
	)
	tone := dtmfTone(770, 1336) // key 5
	src := make([]float32, press1+gap+press2)
	for i := range press1 {
		src[i] = tone(i)
	}
	for i := secondPressStart; i < len(src); i++ {
		src[i] = tone(i)
	}

	events := collect(t, src, 137, EventConfig{
		MinPressDuration:   minPress,
		MinReleaseDuration: minRelease,
	})
	if len(events) != 2 {
		t.Fatalf("got %d events %v, want 2", len(events), events)
	}
	for i, ev := range events {
		if ev.Key != numKey5 {
			t.Errorf("event %d: key = %d (%c), want 5", i, ev.Key, Key(ev.Key))
		}
		if ev.Confidence <= 0 || ev.Confidence > 1 {
			t.Errorf("event %d: confidence %v outside (0, 1]", i, ev.Confidence)
		}
		if ev.Confidence < 0.7 {
			t.Errorf("event %d: confidence %.3f is too low for clean tones", i, ev.Confidence)
		}
		if ev.End <= ev.Start {
			t.Errorf("event %d: empty span [%d, %d)", i, ev.Start, ev.End)
		}
	}
	assertNear(t, "first start", events[0].Start, 0, tol)
	assertNear(t, "first end", events[0].End, press1, tol)
	assertNear(t, "second start", events[1].Start, secondPressStart, tol)
	assertNear(t, "second end", events[1].End, len(src), tol)
}

// TestEventIndependentOfChunking checks that cutting the stream anywhere --
// one sample at a time, in odd sizes, or all at once -- yields identical
// events, including the merged case.
func TestEventIndependentOfChunking(t *testing.T) {
	tone := dtmfTone(770, 1336)
	src := make([]float32, 3000)
	for i := range 1200 {
		src[i] = tone(i)
	}
	// A gap short enough to be bridged by the release window.
	for i := 1400; i < 2600; i++ {
		src[i] = tone(i)
	}
	config := EventConfig{MinPressDuration: 200, MinReleaseDuration: 600}

	want := collect(t, src, len(src), config)
	if len(want) != 1 {
		t.Fatalf("the bridged gap gave %d events, want one merged press", len(want))
	}
	for _, chunk := range []int{1, 2, 7, 51, 100, 333} {
		got := collect(t, src, chunk, config)
		if len(got) != len(want) {
			t.Fatalf("chunk %d: got %d events, want %d", chunk, len(got), len(want))
		}
		if got[0] != want[0] {
			t.Errorf("chunk %d: event %+v, want %+v", chunk, got[0], want[0])
		}
	}
}

// TestEventShortPressIsDropped checks the minimum press duration: a tone burst
// shorter than the setting never becomes an event, even after Flush.
func TestEventShortPressIsDropped(t *testing.T) {
	tone := dtmfTone(770, 1336)
	src := make([]float32, 1000)
	for i := 400; i < 500; i++ {
		src[i] = tone(i)
	}
	if events := collect(t, src, 64, EventConfig{
		MinPressDuration:   400,
		MinReleaseDuration: 200,
	}); len(events) != 0 {
		t.Errorf("a 100-sample burst produced %v, want no event", events)
	}
}

// TestEventRejectsSilenceAndNonDTMF covers the inputs that must never open a
// run: silence, off-grid tones and an off-grid pair with a DTMF pair mixed in
// only where the DTMF pair actually sounds.
func TestEventRejectsSilenceAndNonDTMF(t *testing.T) {
	config := EventConfig{MinPressDuration: 200, MinReleaseDuration: 200}
	if events := collect(t, make([]float32, 3000), 128, config); len(events) != 0 {
		t.Errorf("silence produced events %v", events)
	}

	offGrid := dtmfTone(500, 1100)
	nonDTMF := make([]float32, 3000)
	for i := range nonDTMF {
		nonDTMF[i] = offGrid(i)
	}
	if events := collect(t, nonDTMF, 128, config); len(events) != 0 {
		t.Errorf("off-grid tones produced events %v", events)
	}

	// A DTMF pair over a quiet off-grid interferer still decodes, and only
	// across the span where the pair is present.
	dtmfPair := dtmfTone(770, 1336)
	interferer := dtmfTone(333, 2749)
	mixed := make([]float32, 2000)
	for i := 300; i < 1700; i++ {
		mixed[i] = dtmfPair(i) + 0.3*interferer(i)
	}
	events := collect(t, mixed, 96, config)
	if len(events) != 1 {
		t.Fatalf("DTMF plus interference gave %v, want one event", events)
	}
	if events[0].Key != numKey5 {
		t.Errorf("key = %d (%c), want 5", events[0].Key, Key(events[0].Key))
	}
	assertNear(t, "start", events[0].Start, 300, eventBlockSize)
	assertNear(t, "end", events[0].End, 1700, eventBlockSize)
}

// TestEventDifferentKeysAlwaysSplit checks that a different key starts a new
// event however short the gap, and that events close through Feed rather than
// only at Flush.
func TestEventDifferentKeysAlwaysSplit(t *testing.T) {
	key1 := dtmfTone(697, 1209)
	key5 := dtmfTone(770, 1336)
	src := make([]float32, 2400)
	for i := 200; i < 1100; i++ {
		src[i] = key1(i)
	}
	for i := 1100; i < 2000; i++ {
		src[i] = key5(i)
	}

	ed, err := NewStandardEventDecoder[float32](eventRate, EventConfig{
		MinPressDuration:   200,
		MinReleaseDuration: 400,
	})
	if err != nil {
		t.Fatal(err)
	}
	var mid []Event
	for off := 0; off < len(src); off += 97 {
		mid = append(mid, ed.Feed(src[off:min(off+97, len(src))])...)
	}
	rest := ed.Flush()
	if len(mid)+len(rest) != 2 {
		t.Fatalf("got mid=%v rest=%v, want two events in total", mid, rest)
	}
	// The first event has to close while feeding: nothing may wait for Flush.
	if len(mid) != 1 {
		t.Fatalf("the first event closed at Flush, not Feed: mid=%v", mid)
	}
	if mid[0].Key != numKey1 || rest[0].Key != numKey5 {
		t.Errorf("keys = %c, %c, want 1, 5", Key(mid[0].Key), Key(rest[0].Key))
	}
}

// TestEventTailDoesNotMoveEdges checks that trailing samples too few to fill
// another window cannot change a finished event. The span is determined by the
// full blocks, so it is identical for every tail length and every chunk size.
func TestEventTailDoesNotMoveEdges(t *testing.T) {
	tone := dtmfTone(770, 1336)
	build := func(tail int) []float32 {
		s := make([]float32, 1500+tail)
		for i := 100; i < 1400; i++ {
			s[i] = tone(i)
		}
		return s
	}
	config := EventConfig{MinPressDuration: 200, MinReleaseDuration: 300}
	want := collect(t, build(0), 211, config)
	if len(want) != 1 {
		t.Fatalf("baseline gave %v, want one event", want)
	}
	for _, tail := range []int{1, 17, 50, 51, 52, 100, 204, 205, 206, 400} {
		for _, chunk := range []int{1, 37, 256} {
			got := collect(t, build(tail), chunk, config)
			if len(got) != 1 || got[0] != want[0] {
				t.Errorf("tail %d chunk %d: got %v, want %v", tail, chunk, got, want)
			}
		}
	}
}

// TestEventFloat64 runs the same extraction over the other sample width.
func TestEventFloat64(t *testing.T) {
	const blockSize = eventBlockSize
	dec, err := NewStandardDecoder[float64](eventRate, blockSize)
	if err != nil {
		t.Fatal(err)
	}
	ed, err := NewEventDecoder[float64](dec, EventConfig{
		MinPressDuration:   200,
		MinReleaseDuration: 300,
	})
	if err != nil {
		t.Fatal(err)
	}
	src := make([]float64, 2000)
	for i := 200; i < 1800; i++ {
		tt := float64(i) / eventRate
		src[i] = math.Sin(2*math.Pi*770*tt) + math.Sin(2*math.Pi*1336*tt)
	}
	var events []Event
	events = append(events, ed.Feed(src[:777])...)
	events = append(events, ed.Feed(src[777:])...)
	events = append(events, ed.Flush()...)
	if len(events) != 1 {
		t.Fatalf("got %v, want one event", events)
	}
	if events[0].Key != numKey5 || events[0].Confidence < 0.7 {
		t.Errorf("bad event: %+v", events[0])
	}
}

// TestEventEmptyAndTinyStreams checks that a stream shorter than one block
// never reports anything and does not panic.
func TestEventEmptyAndTinyStreams(t *testing.T) {
	for _, src := range [][]float32{nil, {}, {1, 2, 3}} {
		ed, err := NewStandardEventDecoder[float32](eventRate, EventConfig{})
		if err != nil {
			t.Fatal(err)
		}
		if events := append(ed.Feed(src), ed.Flush()...); len(events) != 0 {
			t.Errorf("%v samples produced events %v", src, events)
		}
		// Flush is idempotent once the stream is drained.
		if events := ed.Flush(); len(events) != 0 {
			t.Errorf("a second Flush produced %v", events)
		}
	}
}

// TestNewEventDecoderRejects covers the constructor's argument checks.
func TestNewEventDecoderRejects(t *testing.T) {
	dec, err := NewStandardDecoder[float32](eventRate, eventBlockSize)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		dec    *Decoder[float32]
		config EventConfig
	}{
		{"nil decoder", nil, EventConfig{}},
		{"hop zero is fine but negative is not", dec, EventConfig{Hop: -1}},
		{"hop past block size", dec, EventConfig{Hop: eventBlockSize + 1}},
		{"negative press duration", dec, EventConfig{MinPressDuration: -1}},
		{"negative release duration", dec, EventConfig{MinReleaseDuration: -1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewEventDecoder[float32](tc.dec, tc.config); err == nil {
				t.Error("expected an error")
			}
		})
	}

	// A hop equal to the block size is allowed and gives non-overlapping
	// blocks.
	if _, err := NewEventDecoder[float32](dec, EventConfig{Hop: eventBlockSize}); err != nil {
		t.Errorf("hop = block size: %v", err)
	}
}

// TestEventDecoderDoesNotAliasFeedResults checks the events Feed returns are
// not shared storage that a later Feed overwrites.
func TestEventDecoderDoesNotAliasFeedResults(t *testing.T) {
	tone := dtmfTone(770, 1336)
	build := func() []float32 {
		s := make([]float32, 5000)
		for i := range 1000 {
			s[i] = tone(i)
		}
		for i := 2000; i < 3000; i++ {
			s[i] = tone(i)
		}
		return s
	}
	ed, err := NewStandardEventDecoder[float32](eventRate, EventConfig{
		MinPressDuration:   200,
		MinReleaseDuration: 300,
	})
	if err != nil {
		t.Fatal(err)
	}
	src := build()
	var first []Event
	var closed []Event
	for off := 0; off < len(src); off += 257 {
		got := ed.Feed(src[off:min(off+257, len(src))])
		if len(got) > 0 {
			closed = append(closed, got...)
			if first == nil {
				first = got
			}
		}
	}
	if len(closed) == 0 {
		t.Fatal("no press ever closed through Feed")
	}
	if len(closed) != 2 {
		t.Fatalf("got %d closed events %v, want both presses to close through Feed", len(closed), closed)
	}
	snapshot := first[0]
	rest := ed.Flush()
	if len(rest) != 0 {
		t.Errorf("Flush after the stream was drained returned %v", rest)
	}
	if first[0] != snapshot {
		t.Errorf("an earlier event changed after later Feed calls: %+v -> %+v", snapshot, first[0])
	}
}
