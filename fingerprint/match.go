package fingerprint

import (
	"cmp"
	"math"
	"slices"
)

// FingerprintStats summarizes a fingerprint in a Result, so the counts behind
// a match can be read without carrying the peaks themselves.
type FingerprintStats struct {
	Peaks  int `json:"peaks"`
	Pairs  int `json:"pairs"`
	Frames int `json:"frames"`
}

// Result is what Match reports.
type Result struct {
	// Matches is how many distinct query pairs placed their anchor at exactly
	// the winning offset. It is counted per pair, so a pair that recurs several
	// times in a repeated rhythm counts once rather than inflating the score.
	Matches int `json:"matches"`
	// Votes is how many query pairs had at least one exact pair match in the
	// reference at any offset. A match needs at least one vote; Matches is the
	// part of them that agrees on Offset.
	Votes int `json:"votes"`
	// Offset is the time, in seconds, by which the reference's copy of the
	// query starts later than the query's own: a query at t corresponds to a
	// reference at t+Offset. A leading silence in the query makes it negative,
	// one in the reference positive. It is the median of the exact per-pair
	// deltas, so it is not limited to whole frames.
	Offset float64 `json:"offset"`
	// Spread is Matches minus the strongest competing offset's count, in pairs.
	// A repeated rhythm that aligns equally well twice has this at zero or
	// below. It is the margin in pairs rather than a ratio, for a caller that
	// wants an absolute number.
	Spread int `json:"spread"`
	// Confidence is the fraction of voting query pairs that agree on Offset,
	// from 0 when none do to 1 when all do. It is a coherence measure rather
	// than a margin: a repeated rhythm that aligns equally well at two offsets
	// still has many pairs agreeing on one of them, and only Spread says that
	// the other offset is just as good.
	Confidence float64 `json:"confidence"`
	// Matched reports whether the evidence is enough to call the recordings
	// the same sound: at least MinMatches pairs agree, more pairs agree than
	// back any other offset, and Confidence is positive.
	Matched bool `json:"matched"`
	// Query and Ref are the sizes of the two fingerprints that were compared.
	Query FingerprintStats `json:"query"`
	Ref   FingerprintStats `json:"ref"`
}

// MinMatches is how many query pairs have to agree on one offset before Match
// calls the recordings the same. Three pairs cannot align by accident as
// readily as one. A repeated rhythm can supply three at several offsets, so the
// match also has to beat every other offset by at least one pair in Spread.
const MinMatches = 3

// Match compares a query to a reference, both made by Analyze. The query is
// the copy being looked for, typically the shorter one, and the reference the
// recording it is looked for in.
//
// Only a pair's two frequencies and their frame gap enter the hash, so an
// overall gain on either side changes nothing. A leading silence on the query
// moves every pair by the same time, which is exactly the offset voted for,
// so it does not break the match.
//
// Match is deterministic: the reference's hashes are sorted before lookup, the
// winning offset is chosen by a total order ending at the smallest absolute
// offset, and the exact offset is the median of a sorted slice.
func Match(query, ref *Fingerprint) Result {
	res := Result{
		Query: FingerprintStats{Peaks: len(query.Peaks), Pairs: len(query.Pairs), Frames: query.Frames},
		Ref:   FingerprintStats{Peaks: len(ref.Peaks), Pairs: len(ref.Pairs), Frames: ref.Frames},
	}
	if len(query.Pairs) == 0 || len(ref.Pairs) == 0 {
		return res
	}

	// A tolerance of half the coarser bin admits a peak that fell on either
	// side of a bin boundary in the two recordings, and is still far below the
	// spacing of anything this package is meant to tell apart: 23 Hz for 1024
	// points at 48 kHz.
	fTol := 0.5 * max(query.Layout.BinHz, ref.Layout.BinHz)
	if !(fTol > 0) || math.IsInf(fTol, 0) || math.IsNaN(fTol) {
		return res
	}
	// A pair's time is read off a frame of its own recording, so the offset is
	// binned by the coarser hop. A pair that slides by one frame between the
	// recordings lands one offset over rather than going uncounted, and the
	// frequency and gap tolerances are what keep that slide from growing.
	tol := max(float64(query.Layout.Hop)/query.Layout.Rate, float64(ref.Layout.Hop)/ref.Layout.Rate)
	if !(tol > 0) || math.IsInf(tol, 0) || math.IsNaN(tol) {
		return res
	}

	// The reference is hashed once; every query pair is looked up in it.
	type entry struct {
		key  uint64
		pair int
	}
	refs := make([]entry, len(ref.Pairs))
	for j, p := range ref.Pairs {
		refs[j] = entry{key: pairKey(p, fTol), pair: j}
	}
	slices.SortFunc(refs, func(a, b entry) int {
		if c := cmp.Compare(a.key, b.key); c != 0 {
			return c
		}
		return cmp.Compare(a.pair, b.pair)
	})

	// Each query pair keeps every place its hash recurs, as a frame offset and
	// the exact time difference behind it. The exact difference is kept so the
	// reported offset is not limited to whole frames.
	type vote struct {
		off   int
		exact float64
	}
	candidates := make([][]vote, len(query.Pairs))
	hits := 0
	for qi, q := range query.Pairs {
		key := pairKey(q, fTol)
		lo, _ := slices.BinarySearchFunc(refs, key, func(e entry, k uint64) int {
			return cmp.Compare(e.key, k)
		})
		for ; lo < len(refs) && refs[lo].key == key; lo++ {
			r := ref.Pairs[refs[lo].pair]
			d := r.T1 - q.T1
			candidates[qi] = append(candidates[qi], vote{off: int(math.Round(d / tol)), exact: d})
		}
		if len(candidates[qi]) > 0 {
			hits++
		}
	}
	res.Votes = hits
	if hits == 0 {
		return res
	}
	// count[o] is the number of distinct query pairs that have a candidate at
	// frame offset o. Counting per pair rather than per candidate is what keeps
	// a pair that recurs several times in a repeated rhythm from casting the
	// same vote more than once.
	distinct := make(map[int]int, len(query.Pairs))
	for _, cs := range candidates {
		seen := make(map[int]bool, len(cs))
		for _, v := range cs {
			if !seen[v.off] {
				seen[v.off] = true
				distinct[v.off]++
			}
		}
	}
	bestOff, bestCount, second := pickOffset(distinct)
	if bestCount == 0 {
		return res
	}

	// The exact offset comes from the pairs that land on the winning frame. Each
	// such pair contributes its own exact delta, so the median cancels the
	// rounding that put it on that frame.
	var ds []float64
	for _, cs := range candidates {
		var exact float64
		found := false
		for _, v := range cs {
			if v.off == bestOff {
				exact, found = v.exact, true
				break
			}
		}
		if found {
			ds = append(ds, exact)
		}
	}
	res.Matches = bestCount
	res.Spread = bestCount - second
	res.Confidence = float64(bestCount) / float64(hits)
	res.Matched = res.Matches >= MinMatches && res.Spread > 0 && res.Confidence > 0
	slices.Sort(ds)
	res.Offset = median(ds)
	return res
}

// pairKey packs a pair's two frequencies and its frame gap into one key, at the
// given frequency tolerance. Each field is a signed 21-bit integer: at a 23 Hz
// tolerance that covers +-100 kHz, and a 21-bit gap covers far more frames than
// any audio capture holds. Frequencies and gaps beyond that range are clamped
// into it rather than wrapped, so an absurd input cannot turn into a key that
// collides with a plausible one.
func pairKey(p Pair, fTol float64) uint64 {
	return uint64(quantize(p.F1, fTol)&keyMask) |
		uint64(quantize(p.F2, fTol)&keyMask)<<keyBits |
		uint64(int64(p.Dt)&keyMask)<<(2*keyBits)
}

const (
	keyBits = 21
	keyMask = 1<<keyBits - 1
)

// quantize rounds f to the nearest multiple of tol and clamps it into the
// signed 21-bit field a key uses.
func quantize(f, tol float64) int64 {
	q := math.Round(f / tol)
	const lim = 1<<keyBits - 1
	switch {
	case math.IsNaN(q) || q > lim:
		// NaN would convert to a platform-defined integer, so it is pinned to
		// the same value as an out-of-range frequency rather than allowed to
		// make the key depend on the architecture.
		q = lim
	case q < -lim:
		q = -lim
	}
	return int64(q)
}

// pickOffset returns the frame offset with the most pairs, that count, and the
// strongest count at an offset more than one frame away from it.
//
// A tie goes to the offset nearest zero and then to the smaller one, so a
// repeated rhythm with several equally good alignments reports the one that
// assumes the least silence -- the smallest correction, and the answer a caller
// can reproduce. The runner-up excludes the neighboring frames because those
// are the same alignment seen with a frame of jitter, not a different one.
func pickOffset(count map[int]int) (off, best, second int) {
	// The offsets come from a map, so the order is not defined; every
	// comparison here is on values, and the accumulation below is a maximum
	// over the same set in any order.
	best = -1
	for o, n := range count {
		if n > best || (n == best && nearer(o, off)) {
			off, best = o, n
		}
	}
	if best <= 0 {
		return 0, 0, 0
	}
	for o, n := range count {
		if abs(o-off) > 1 {
			second = max(second, n)
		}
	}
	return off, best, second
}

// nearer orders offsets by absolute value and then by value.
func nearer(a, b int) bool {
	if abs(a) != abs(b) {
		return abs(a) < abs(b)
	}
	return a < b
}

func abs(n int) int {
	if n < 0 {
		return -n
	}
	return n
}

func median(sorted []float64) float64 {
	switch {
	case len(sorted) == 0:
		return 0
	case len(sorted)%2 == 1:
		return sorted[len(sorted)/2]
	}
	return (sorted[len(sorted)/2-1] + sorted[len(sorted)/2]) / 2
}
