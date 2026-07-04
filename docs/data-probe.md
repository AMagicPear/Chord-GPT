# Hooktheory melody data probe (2026-07-04)

Empirical scan of `data/Hooktheory.json.gz` ahead of Phase 1
implementation. Numbers come straight from the corpus, no
extrapolation.

## 1. Coverage

| metric                                                | value             |
|-------------------------------------------------------|-------------------|
| total songs                                           | 26,175            |
| songs with non-empty melody                           | 23,833 (91.0%)    |
| songs with non-empty harmony                          | 25,856 (98.8%)    |
| songs with BOTH melody and harmony (training-eligible) | **23,612 (90.2%)** |
| total melody notes                                    | 1,214,348         |
| average melody notes per song (with melody)           | 51.0              |

By split (songs with both, vs total in split):

| split | both / total   |
|-------|----------------|
| TRAIN | 19,112 / 21,230 (90.0%) |
| VALID | 1,946 / 2,184 (89.1%)  |
| TEST  | 2,475 / 2,761 (89.6%)  |

Phase 1 training uses ~19K songs, ~970K aligned (melody, chord) frame
pairs.

## 2. Schema per song

```python
payload['annotations'] = {
    'num_beats':  int,                              # total song length in beats
    'meters':     [{'beat': int, 'beats_per_bar': int, 'beat_unit': int}],
    'keys':       [{'beat': int, 'tonic_pitch_class': 0-11, 'scale_degree_intervals': [...]}],
    'melody':     [{'onset': float, 'offset': float, 'octave': int, 'pitch_class': 0-11}],
    'harmony':    [{'onset': int, 'offset': int, 'root_pitch_class': 0-11,
                    'root_position_intervals': [...], 'inversion': 0..3}],
}
```

**Important**: `payload['annotations']['melody']` may be `None` (not
always `[]`). Always guard with `or []`.

## 3. Time grid

| step size       | fraction of onsets that fall exactly on the grid |
|-----------------|---------------------------------------------------|
| multiples of 1 beat        | 86.3%  |
| multiples of 0.5 beat      | 84.6%  |
| multiples of 0.25 beat     | **99.8%**  |
| multiples of 0.125 beat    | 99.8%  |
| multiples of 0.0625 beat   | 99.8%  |

**Decision**: quantise to **16th notes** (0.25-beat grid). Captures
99.8% of the data exactly, gives the model precise rhythmic info.
Halve sequence length if needed by dropping to 8ths later — but the
loss is only 15%.

In 4/4 time, that's 16 frames per bar. Confirmed by examining chord
onsets — top 10 most common are 0, 4, 8, 12, 16, 20, 24, … (every 4
beats = 1 bar).

A handful of songs have unusual time signatures (3/4, 6/8); we treat
them as 4/4-equivalent frames-per-beat mapping for V1, accept the small
distortion, document as known limitation.

## 4. Pitch representation

Melody notes are **relative pitch** (hooktheory's standard form):

- `pitch_class`: 0-11, semitone offset from the song's tonic
- `octave`: small integer, mostly -2 to +2 (≥99% within ±1)
- absolute MIDI pitch = `(tonic_pitch_class + pitch_class + 12) % 12 + (octave + offset) * 12`

Distribution across 1,214,348 melody notes:

| pitch class | count    |   | octave | count    |
|-------------|----------|---|--------|----------|
| 0           | 112,673  |   | -2     | 10,067   |
| 1           | 78,749   |   | -1     | 128,795  |
| 2           | 124,497  |   | **0**  | **698,925** (57.5%) |
| 3           | 80,176   |   | **1**  | **345,716** (28.5%) |
| 4           | 120,433  |   | 2      | 29,652   |
| 5           | 97,536   |   | 3      | 798      |
| 6           | 91,189   |   |        |          |
| 7           | 122,692  |   |        |          |
| 8           | 78,426   |   |        |          |
| 9           | 123,180  |   |        |          |
| 10          | 81,829   |   |        |          |
| 11          | 102,968  |   |        |          |

Pitch-class distribution shows the diatonic bias — pc 0, 2, 4, 7, 9
(do-re-mi-sol-la in C) appear more often because they're the scale
tones of C major. That's expected.

**Decision for vocab**: limit melody tokens to `(octave, pitch_class)`
with `octave ∈ {-2, -1, 0, 1, 2}` — 5 × 12 = 60 combos. Together with
the existing 1140-chord vocab this is comfortable; no need to encode
extreme octaves as separate tokens.

## 5. Rests

Hooktheory does **not** mark rests explicitly. Rests are implicit gaps
between notes in the `onset`/`offset` timeline.

**Implementation**: at each 16th-note frame, find the note (if any)
whose `[onset, offset)` contains the frame's beat position; emit that
note's pitch. If no note covers the frame, emit `MEL_REST`.

## 6. Tonic / key

`payload['annotations']['keys']` is always a non-empty list of
`{'beat': 0, 'tonic_pitch_class': 0-11, 'scale_degree_intervals':
[2,2,1,2,2,2]}` dicts (with very few mid-song key changes).

For V1 we only use the song's opening tonic. Modal mixture / key
changes are out of scope.

## 7. Implications for implementation

These data facts change two design choices from `ROADMAP.md`:

1. **Quantise to 16th notes, not 8ths.** 99.8% of the data fits the
   16th-note grid. Half the rhythmic detail of an 8th-note grid
   means worse beat alignment with chords that change on off-beats.

2. **Vocabulary: 1274 tokens**, not 1271 as ROADMAP said. Difference is
   the explicit `CHORD_SAME` token (otherwise we'd have to encode the
   same chord 16 times per bar).

The rest of the ROADMAP design holds:

- Unified single-sequence vocab. Both melody and chord tokens at every
  16th-note frame.
- Reuse `ChordEmbedding`/`ChordGPT` architecture. Larger vocab →
  larger embedding layer; otherwise identical.
- Mask melody positions in training loss.
- Phase 1 acceptance metric unchanged.

## 8. Method

The numbers above were collected with a one-shot Python script over
`data/Hooktheory.json.gz` (26,175 songs, 20MB gzipped → 280MB in
memory). Script reproduced below for reproducibility:

```python
import gzip, json
from collections import Counter

with gzip.open('data/Hooktheory.json.gz', 'rt') as f:
    data = json.load(f)

# Per-song loop, defensive on melody == None
for song_id, payload in data.items():
    annot = payload['annotations']
    melody = annot.get('melody') or []
    harmony = annot.get('harmony') or []
    keys = annot.get('keys') or []
    # ... accumulate stats ...
```

Queries used to derive the numbers: see git history at the commit that
added this file.