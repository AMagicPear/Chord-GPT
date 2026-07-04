# Chord-GPT

A small GPT-style Transformer that learns chord progressions from
**Hooktheory's sheetsage** dataset (21K pop songs) and harmonises
user melodies in their actual musical key.

> **Current branch: `tonnetz-embedding`** — chord tokens are positions
> in the Tonnetz lattice. See [`docs/TONNETZ_DESIGN.md`](docs/TONNETZ_DESIGN.md)
> for the design rationale and [`docs/ROADMAP.md`](ROADMAP.md) for the
> rollout plan. The `main` branch retains the chromatic-pitch encoding.

## Why Tonnetz

The classic chord-encoding formula `token = root_pitch_class * 95 + interval_code`
spreads chords across a 12×95 grid where the 12 root values are ordered
by *chromatic pitch*, not by *harmonic function*. The model has to learn
12 separate function tables ("I in C major", "I in D major", ...) when
in reality those are the same chord.

Tonnetz encodes chords as positions in a 2D lattice:

```
  +C: up a major third
  +F: up a perfect fifth

  C major     → (F=0,  C=−1)
  G major (V) → (F=+1, C=−1)
  F major (IV)→ (F=−1, C=−1)
  A minor (vi)→ (F=+1, C=0)
```

Voice leading = short paths in the lattice. The model learns ONE set of
harmonic patterns; transposition is handled by adding the user's
detected tonic at the boundary.

## Quick start

```bash
# install
uv pip install -r requirements.txt

# build the Tonnetz dataset (caches to ./cache/)
python -m src.train --data-kind unified --steps 8000 \
    --n-layer 4 --n-head 4 --n-embd 128 --batch-size 32 \
    --block-size 256 --patience 5

# harmonise a MIDI melody
python scripts/harmonize_midi.py \
    --midi path/to/melody.mid \
    --time-signature 4/4 --num-bars 16 \
    --temperature 0.8 --top-k 30 --seed 0
```

## Architecture

```
Input MIDI melody  (absolute MIDI pitches, any key)
       │
       │  Krumhansl-Schmuckler key detection
       ▼
Detected tonic, mode
       │
       │  subtract tonic → relative pitch
       ▼
input_seq  (BOS, mel, chord, mel, chord, ..., BAR, ..., EOS)
       │
       ▼
ChordGPT (4-layer, 4-head, 128-dim)
       │
       │  predict each chord position autoregressively
       ▼
chord tokens  (Tonnetz positions)
       │
       │  decode → relative root, quality, then add tonic
       ▼
2-track MIDI output  (melody + chord progression in user's key)
```

## Numbers (current branch)

| Metric | Value |
|:--|:--|
| Test chord ACC | **92.84%** |
| Best val loss | **0.2692** (8K steps) |
| Vocab size | 1105 (3 special + 128 melody + 1040 chord + 1 PAD) |
| Train songs | 20,969 (Hooktheory unified) |
| Model params | ~1M |
| Training time | ~10 min on MPS |

## What's in each file

```
src/
  tonnetz.py          (F, C, Q) coordinate math + token encoding
  key_detector.py     Krumhansl-Schmuckler algorithm
  chord_vocab.py      Tonnetz-based chord vocab (encode/decode)
  melody_parser.py    Relative-pitch frame-aligned sequence builder
  dataset.py          Hooktheory loader with tonic extraction
  model.py            minGPT-style ChordGPT (vocab-agnostic)
  train.py            Training loop with cosine LR + early stopping
scripts/
  prepare_dataset.py  Hooktheory downloader/extractor
  harmonize.py        CLI: text-based melody → chord progression
  harmonize_midi.py   CLI: MIDI melody → MIDI melody+chord 2-track output
  evaluate.py         Frame-level chord accuracy evaluator
  evaluate_harmonize.py Frame-level harmonisation accuracy
tests/
  test_tonnetz.py             13 tests on coordinate math
  test_key_detector.py        15 tests on K-S algorithm
  test_melody_parser.py       24 tests on relative-pitch parsing
  test_model.py               5 tests on forward/backward/generate
docs/
  TONNETZ_DESIGN.md  The Tonnetz-encoding design document
  data-probe.md       Empirical scan of Hooktheory data shapes
```

## What's different from `main`

| | `main` | `tonnetz-embedding` (this branch) |
|:--|:--|:--|
| Pitch space | absolute MIDI | relative to song tonic |
| Chord token | `root_pitch * 95 + quality` (1140) | Tonnetz (F, C, Q) (1040) |
| Key detection | none | Krumhansl-Schmuckler at inference |
| Output key | arbitrary / wrong | user's actual key |
| Test ACC | 92.5% | **92.84%** |
| Best val loss | 0.374 | **0.2692** |

## Limitations

- **Quality bucketing**: only 15 of Hooktheory's 95 quality codes have
  dedicated buckets. Rare shapes fall back to "other".
- **Key detection**: K-S is a 1986 algorithm. It works for clear cases
  but can be fooled by very short melodies or modal mixture.
- **Single key per song**: no support for modulation mid-song yet.
- **Inference range**: 5-octave melody window (-2 to +2 octaves from
  tonic) and 13-fifth Tonnetz range (-6 to +6 from tonic). Extreme
  progressions clamp to the boundary.

## References

- Krumhansl, C. L., & Schmuckler, M. A. (1986). *Analyzing tonal music:
  such as the final of a piece or the tonic of a key has a higher
  averaged pitch prominence than the other pitches of the scale.*
- Cohn, R. (1997). *Neo-Riemannian Operations, Parsimonious Trigrams,
  and Their Tonnetz Representations.*
- Hooktheory dataset (sheetsage): https://github.com/chrisdonahue/sheetsage