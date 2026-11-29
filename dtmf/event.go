package dtmf

import (
	"errors"

	"samuelks.com/dsp"
)

// Event is one key press: a run of consecutive sliding-window blocks that all
// decode to the same Key, joined across any gap shorter than the configured
// release time.
//
// Start is the index, in the stream fed to an EventDecoder, of the first
// sample of the first block that decoded to Key; End is one past the last
// sample of the last such block. Detection works in windows, so both edges are
// resolved to the window hop, not to the sample.
//
// Confidence is the mean of the per-block confidences of the blocks that make
// up the event: the fraction of each block's energy carried by its two DTMF
// bins, from zero toward one. A clean press sits near one; noise or a
// competing tone that still passes every validity test pulls it down.
type Event struct {
	Key        int
	Start, End int
	Confidence float64
}

// EventConfig configures an EventDecoder. Durations are in samples. A zero
// field takes its default, so the zero EventConfig asks for all defaults.
type EventConfig struct {
	// Hop is how far the window advances between blocks, in samples. It must
	// not exceed the decoder's block size. Default: a quarter of the block.
	Hop int

	// MinPressDuration is the shortest press that is reported. A run that ends
	// before it reaches this length is dropped as a glitch. Default: one block
	// size, roughly the length of the shortest DTMF digit at the decoder's
	// block size.
	MinPressDuration int

	// MinReleaseDuration is how long a key has to be absent before another
	// press of the same key becomes a separate event. A shorter gap is bridged
	// and the two runs are one press; a different key always starts a new
	// event regardless of the gap. Zero splits on the first block that no
	// longer decodes the key. Default: one block size.
	MinReleaseDuration int
}

// EventDecoder turns a stream of samples into key-press events. It drives a
// Decoder over a sliding window and merges the per-block answers into events
// with start and end samples, so a long press is one event and a repeat after
// a real release is another.
//
// Feed takes chunks of any length, including chunks shorter than a block:
// samples are buffered until a full window is ready, so the events depend only
// on the stream, not on where its chunks were cut. It is not safe for
// concurrent use, and one EventDecoder follows one stream.
type EventDecoder[T dsp.Float] struct {
	decoder    *Decoder[T]
	blockSize  int
	hop        int
	minPress   int
	minRelease int

	// window holds the blockSize most recent samples in a ring. write is where
	// the next sample goes. Until fill blockSize samples have arrived the ring
	// is short, so the first block is the one that ends on the blockSize'th
	// sample; earlier partial windows are never decoded.
	window []T
	write  int
	fill   int
	// fed is the number of stream samples handed over so far, including samples
	// still waiting in the ring and any tail Flush leaves untouched.
	fed int
	// nextBlockFed is the fed count at which the next window is due: the first
	// block ends on the blockSize'th sample, then every hop samples.
	nextBlockFed int
	// block is the scratch a block is copied into, contiguously, for the
	// decoder.
	block []T

	runKey           int
	runStart, runEnd int
	runConfSum       float64
	runBlocks        int
	// gapBlocks counts the NoKey blocks since the run's last key block; -1 marks
	// that there is no open run.
	gapBlocks int
}

// NewEventDecoder returns an EventDecoder over dec, whose block size fixes the
// analysis window. The decoder is used as given and may be shared with no one:
// an EventDecoder owns it for the stream's lifetime. Each zero field of config
// takes its default, see EventConfig.
func NewEventDecoder[T dsp.Float](dec *Decoder[T], config EventConfig) (*EventDecoder[T], error) {
	if dec == nil {
		return nil, errors.New("dtmf: NewEventDecoder needs a decoder")
	}
	hop := config.Hop
	if hop == 0 {
		hop = dec.blockSize / 4
	}
	if hop <= 0 || hop > dec.blockSize {
		return nil, errors.New("dtmf: hop must be within 1..block size")
	}
	if config.MinPressDuration < 0 || config.MinReleaseDuration < 0 {
		return nil, errors.New("dtmf: durations must not be negative")
	}
	minPress := config.MinPressDuration
	if minPress == 0 {
		minPress = dec.blockSize
	}
	minRelease := config.MinReleaseDuration
	if minRelease == 0 {
		minRelease = dec.blockSize
	}
	return &EventDecoder[T]{
		decoder:      dec,
		blockSize:    dec.blockSize,
		hop:          hop,
		minPress:     minPress,
		minRelease:   minRelease,
		window:       make([]T, dec.blockSize),
		block:        make([]T, dec.blockSize),
		nextBlockFed: dec.blockSize,
		runKey:       NoKey,
		gapBlocks:    -1,
	}, nil
}

// NewStandardEventDecoder is NewEventDecoder over a standard-keypad Decoder
// built for sampleRate and the usual 25 ms block size (205 samples at 8 kHz,
// scaled with the rate). The sample type has to be given, as in
// NewStandardEventDecoder[float32](8000, dtmf.EventConfig{}).
func NewStandardEventDecoder[T dsp.Float](sampleRate float64, config EventConfig) (*EventDecoder[T], error) {
	blockSize := int(205 * sampleRate / 8000)
	dec, err := NewStandardDecoder[T](sampleRate, blockSize)
	if err != nil {
		return nil, err
	}
	return NewEventDecoder[T](dec, config)
}

// Feed consumes a chunk of the stream of any length, including a short one or
// nil, and returns the events that have finished within it. A returned slice is
// freshly allocated and may be kept. Events for a key still being sounded stay
// open and come back from a later Feed or from Flush.
func (e *EventDecoder[T]) Feed(src []T) []Event {
	var events []Event
	for _, sample := range src {
		e.window[e.write] = sample
		e.write++
		if e.write == e.blockSize {
			e.write = 0
		}
		e.fed++
		if e.fill < e.blockSize {
			e.fill++
		}
		if e.fill < e.blockSize || e.fed < e.nextBlockFed {
			continue
		}
		events = e.decodeBlock(events)
		e.nextBlockFed += e.hop
	}
	return events
}

// decodeBlock copies the blockSize most recent samples, in stream order, into
// the scratch and folds the decoder's answer into the open run. The block ends
// on the sample just written, so it starts at fed-blockSize.
func (e *EventDecoder[T]) decodeBlock(events []Event) []Event {
	// The oldest sample sits at write once the ring has wrapped, or at the
	// beginning while the first blockSize samples are still filling it.
	first := e.write
	n := copy(e.block, e.window[first:])
	copy(e.block[n:], e.window[:first])
	key, _, confidence := e.decoder.feed(e.block)
	blockStart := e.fed - e.blockSize
	return e.decide(events, key, confidence, blockStart, e.blockSize)
}

// decide folds one block's answer into the open run, closing runs that have
// seen a long enough release or a different key. blockStart and blockLen place
// the block in the stream; the block spans [blockStart, blockStart+blockLen).
func (e *EventDecoder[T]) decide(events []Event, key int, confidence float64, blockStart, blockLen int) []Event {
	blockEnd := blockStart + blockLen
	if key == NoKey {
		if e.gapBlocks >= 0 {
			e.gapBlocks++
			if e.gapBlocks*e.hop >= e.minRelease {
				events = e.closeRun(events)
			}
		}
		return events
	}

	if e.gapBlocks < 0 {
		// No open run: this block starts one.
		e.runKey, e.runStart, e.runEnd = key, blockStart, blockEnd
		e.runConfSum, e.runBlocks = confidence, 1
		e.gapBlocks = 0
		return events
	}

	if key == e.runKey && e.gapBlocks*e.hop < e.minRelease {
		// Same key inside the release window: a bridged gap, still one press.
		e.runEnd = blockEnd
		e.runConfSum += confidence
		e.runBlocks++
		e.gapBlocks = 0
		return events
	}

	// Either a different key, or the same key after a release long enough to
	// count as a new press. Close the old run and open the new one.
	events = e.closeRun(events)
	e.runKey, e.runStart, e.runEnd = key, blockStart, blockEnd
	e.runConfSum, e.runBlocks = confidence, 1
	e.gapBlocks = 0
	return events
}

// closeRun emits the open run if it reaches the minimum press length and clears
// the run state.
func (e *EventDecoder[T]) closeRun(events []Event) []Event {
	if e.gapBlocks >= 0 && e.runEnd-e.runStart >= e.minPress {
		events = append(events, Event{
			Key:        e.runKey,
			Start:      e.runStart,
			End:        e.runEnd,
			Confidence: e.runConfSum / float64(e.runBlocks),
		})
	}
	e.runKey = NoKey
	e.gapBlocks = -1
	e.runBlocks = 0
	e.runConfSum = 0
	return events
}

// Flush closes the press, if any, that is still open and returns it as an
// event when it reaches the minimum press length, together with nothing on any
// later call. The fewer than hop samples left at the tail of the stream have
// never completed a window, so they take no part in any event.
func (e *EventDecoder[T]) Flush() []Event {
	if e.gapBlocks < 0 {
		return nil
	}
	return e.closeRun(nil)
}
