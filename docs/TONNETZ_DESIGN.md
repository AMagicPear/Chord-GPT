# Tonnetz Embedding — Design Document

> Status: implemented flat-token v1; factorised-embedding ablation pending

## Motivation

The current chord tokenization `token = root_pitch_class * 95 + interval_code`
spreads 1140 chord tokens across a 12×95 grid where the 12 "root pitch
class" values are ordered by chromatic pitch, not by harmonic function.

Concretely:
- `root_pitch_class=0` represents I in C major, VI in A major, III in
  F major — three different **functions** in three different keys.
- The model has to learn 12 separate "function tables" because the
  same token plays a different role depending on the song's tonic.

Tonnetz (Neo-Riemannian theory) places triads on a 2D lattice where
**harmonic distance** is Euclidean distance in the lattice:

```
              C  E  G#  C#  F   A  C
              ↑  ↑  ↑   ↑   ↑   ↑  ↑
   fifths:    0  -  -   -   -   -  →  +1 → G, +2 → D, ...
              ↓  ↓  ↓   ↓   ↓   ↓  ↓
```

- **+1 on the F-axis** = up a perfect fifth (C → G)
- **+1 on the C-axis** = up a major third (C → E)

Voice leading between chords = short paths in this lattice. The "I-IV-V-I"
progression, for example, traces a small triangle.

Encoding chords relative to the tonic makes equivalent harmonic functions
share IDs across keys. Related chords are close in the symbolic `(F, C)`
coordinate system, but v1 linearises those coordinates and uses a standard
lookup embedding; numeric ID distance does not guarantee learned embedding
distance. A factorised `E_F + E_C + E_Q` variant is required to impose the
lattice geometry explicitly.

## Coordinate system

For a chord with **relative root** `r` (pitch class offset from song
tonic, 0–11) and **interval shape** `s` (chord type), we compute three
Tonnetz coordinates:

| Coord | Meaning | Range | Notes |
|:--|:--|:--|:--|
| `F` | fifths distance from tonic | `[-6, +6]` | One full cycle of fifths |
| `C` | major-thirds distance from tonic | `[-2, +2]` | One half-cycle of thirds |
| `Q` | quality code | `[0, 14]` | 15 most common chord types |

**Computing `F`** (cycle of fifths position):
- `(r * 7) mod 12` gives position in standard cycle (C=0, G=1, D=2, ...)
- Centred to `[-6, +6]` by subtracting 12 if > 6

**Computing `C`** (cycle of thirds position):
- `r mod 3 - 1` gives position in {C, E, G#} cycle (centred to [-1, +1])
- +1 for minor quality (Neo-Riemannian R transformation)

**Computing `Q`**: bucketed interval shape:
- major, minor, dom7, maj7, min7, dim, dim7, aug, sus2, sus4, m7b5,
  maj9, min9, 9, add9

Out-of-range `r` (rare modulations) clamps to the nearest bin.

## Token encoding

```
chord_token = F_idx * (NUM_C * NUM_Q) + C_idx * NUM_Q + Q_id
```

With `NUM_F = 13`, `NUM_C = 5`, `NUM_Q = 15`:
**chord vocab size = 13 × 5 × 15 = 975 tokens**

Slightly smaller than the current 1140, but **every token now has a
musical meaning** (a position in the lattice).

## Why relative pitch (not absolute)?

The Hooktheory dataset stores melody `pitch_class` and chord
`root_pitch_class` as **absolute MIDI pitch classes** (verified by
inspection of the corpus).

For Tonnetz to work as intended, we need the Tonnetz axes to be
**relative to the song's tonic**, not absolute. This requires:

1. **Training**: subtract `keys[0].tonic_pitch_class` from every melody
   `pitch_class` and every chord `root_pitch_class`.
2. **Inference**: detect the user's key from their melody
   (Krumhansl-Schmuckler), subtract the detected tonic, run the model,
   then add the detected tonic back when emitting MIDI notes.

## Inference-time key detection

Krumhansl-Schmuckler algorithm:
1. Build a duration-weighted pitch-class histogram of the user's melody.
2. Correlate against 24 canonical profiles (12 major + 12 minor keys).
3. Highest correlation = detected key.

Implementation: ~30 lines.

## Data flow

```
Training:
  Hooktheory JSON
    ↓ load_full_annotations (with tonic)
    ↓ subtract tonic from melody.pitch_class and chord.root_pitch_class
    ↓ build_melody_sequences (relative)
    ↓ align_song_to_frames (Tonnetz tokenization)
  → MelodyChordDataset
    ↓ token batches
  → GPT model
    ↓ trained weights

Inference (MIDI):
  User MIDI
    ↓ load_melody_mido (absolute pitches)
    ↓ K-S key detection
    ↓ subtract detected_tonic
    ↓ build_input_sequence (relative)
  → GPT model
    ↓ output chord tokens (Tonnetz)
    ↓ add detected_tonic
    ↓ render MIDI (absolute pitches)
```

## Expected benefits

1. **12× data efficiency** — the same `I-V-vi-IV` pattern in any key
   becomes the same token sequence.
2. **Better generalization** — model learns harmonic *relationships*,
   not key-specific lookup tables.
3. **Aligned output** — output chords land in the user's actual key
   instead of the model's "implicit" key.
4. **Smaller vocab** — 975 vs 1140 tokens, simpler embedding table.

## Risks

1. **Quality bucketing loses info** — Hooktheory has 95 quality codes;
   we collapse to 15. Rare chord types become "unknown" or get bucketed.
2. **Tonnetz assumes major-key centric view** — minor keys / modal
   mixture may not fit cleanly.
3. **Key detection is imperfect** — wrong detection → wrong output key.

## Files in this branch

| File | Status |
|:--|:--|
| `src/tonnetz.py` | NEW — coordinate math, token encode/decode |
| `src/key_detector.py` | NEW — Krumhansl-Schmuckler |
| `src/chord_vocab.py` | REWRITTEN — Tonnetz-based |
| `src/melody_parser.py` | REWRITTEN — tonic-aware, relative pitch |
| `src/dataset.py` | REWRITTEN — reads tonic from Hooktheory |
| `src/model.py` | UNCHANGED — minGPT architecture |
| `src/train.py` | UNCHANGED — training loop |
| `scripts/harmonize.py` | MIDI key detection + tonic-relative decode |
| `scripts/harmonize.py` | REWRITTEN — Tonnetz decode |
| `tests/test_tonnetz.py` | NEW |
| `tests/test_key_detector.py` | NEW |
| `tests/test_chord_vocab.py` | REWRITTEN |
| `tests/test_melody_parser.py` | REWRITTEN |
| `tests/test_model.py` | UNCHANGED |
| `docs/TONNETZ_DESIGN.md` | NEW — this file |
| `README.md` | REWRITTEN |
| `ROADMAP.md` | REWRITTEN |
