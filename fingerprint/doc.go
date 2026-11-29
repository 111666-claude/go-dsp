// Package fingerprint identifies audio from its spectral landmarks.
//
// A Fingerprint cuts mono PCM into overlapping frames, keeps the strongest
// local maxima of each frame's magnitude spectrum as peaks, and pairs each peak
// with a few later ones. The pairing keeps the two peak frequencies and their
// time gap, which is the part of a sound that survives a change in level or a
// leading silence: a global gain scales every frame's magnitudes equally, and
// a leading silence only moves both peaks of a pair along the time axis by the
// same amount.
//
// Match compares a reference against a query by voting the time offset of every
// query pair that recurs in the reference, and reports how many of the query's
// pairs agree on the best offset and how strongly that offset beats the next
// one. It never looks at sample amplitudes across recordings, so two copies of
// the same prompt at different volumes produce the same landmarks.
//
// The analysis is deterministic: peaks and pairs are ordered by time and then
// frequency, ties are broken by bin, and an ambiguous match (one repeated rhythm
// gives several equally good offsets) resolves to the smallest absolute offset.
// Silence yields no peaks, and a recording shorter than one frame yields none
// either; both give an empty fingerprint rather than an error or an
// out-of-range read.
package fingerprint
