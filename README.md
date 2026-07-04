# ChordGPT

A small GPT-style Transformer that learns chord progressions from the
[Hooktheory](https://www.hooktheory.com/) sheet-music corpus.

*Originally developed as a NJUPT STITP (大学生创新创业训练计划) project on
AI-assisted music generation.*

> **Status (2026-07):** training pipeline + sampling + chord encoder are all
> working end-to-end on CPU / MPS / CUDA. A pretrained checkpoint is
> committed via Git LFS — see [Pretrained checkpoint](#pretrained-checkpoint).

---

## Quick start

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Fetch the dataset (~20 MB compressed, ~340K chord annotations)
python scripts/prepare_dataset.py
# Or, if you already have the official tarball on disk:
python scripts/prepare_dataset.py --from-tarball /Volumes/PerryDisk/MIDI数据集/HookTheory.tar.gz

# 3. Sanity-check the chord vocabulary and model
python -m unittest discover tests

# 4. Train (early-stopping on val loss; ~3 minutes on MPS)
python -m src.train \
    --steps 8000 --batch-size 128 --block-size 16 \
    --n-layer 3 --n-head 3 --n-embd 96 --dropout 0.2 \
    --lr 3e-4 --warmup 400 --patience 6 --device mps

# 5. Sample
python scripts/sample.py --num-samples 8 --max-new-tokens 16 --top-k 20 --temperature 0.9

# 6. Evaluate on the held-out test split
python scripts/evaluate.py --split test --num-batches 50

# 7. Harmonize a user melody (Phase 1 — melody → chord)
python scripts/harmonize.py \
    --melody "60,62,64,65,67,69,71,72" \
    --num-bars 4 --temperature 1.3 --top-k 40

# 8. Harmonize a .mid melody file (auto-detects time signature)
python scripts/harmonize_midi.py \
    --midi path/to/melody.mid \
    --time-signature auto \
    --temperature 1.0 --top-k 40
```

---

## Pretrained checkpoint

The committed checkpoint is now a single **unified** model — it does both
chord-only completion AND melody-conditioned chord generation.

| file                              | what it does                              | test metric                  |
|-----------------------------------|-------------------------------------------|------------------------------|
| `checkpoints/best.pt`             | Unified (chord-only & melody→chord)       | **test chord-acc 92.5%**, val loss 0.37 |

The previous Phase 1 (`best_melody.pt`, ACC 91.4%) and an earlier chord-only
checkpoint are still on the LFS for reference (`best_melody.pt`,
`final_melody.pt`). See git history for `7d8f724` (Phase 0 chord-only
baseline, val 2.60, perplexity 13.44) and `9c3b8fd` (Phase 1
melody-only, val 0.50, ACC 91.4%).

First-time setup on a new machine:

```bash
brew install git-lfs      # or apt-get install git-lfs
git lfs install
git lfs pull              # fetch the actual blobs
```

Then skip training and run any of:

```bash
# chord-only baseline sample / evaluate (uses an older checkpoint; the
# same effects are achievable by passing --melody to harmonize.py with
# all-rest input)
python scripts/sample.py --num-samples 8 --max-new-tokens 16 --top-k 20
python scripts/evaluate.py --split test --num-batches 50

# Unified model — pitch-list or .mid melody input
python scripts/harmonize.py --melody "60,62,64,65,67,69,71,72" --num-bars 4
python scripts/harmonize_midi.py --midi path/to/melody.mid --time-signature auto
python scripts/evaluate_harmonize.py --split test --num-batches 50
```

Training curves: `checkpoints/train_log.jsonl`,
`checkpoints/train_log_melody.jsonl`.

| field                   | value                          |
|-------------------------|--------------------------------|
| params                  | ~280K                          |
| n_layer / n_head / n_embd | 3 / 3 / 96                    |
| block_size / dropout    | 16 / 0.2                       |
| training steps          | 8000 (with `--patience 6`)     |
| val loss                | 2.60                           |
| test perplexity         | 13.44                          |

Training curve: `checkpoints/train_log.jsonl`.

---

## Background

This started as a NJUPT STITP (大学生创新创业训练计划) project exploring
whether a Transformer can generate musically plausible chord progressions.

### Why Hooktheory

Most public MIDI datasets target classical or game music where chords
are not always cleanly separated from melody. Hooktheory's 20K+
pop-song sheets have explicit, consistent chord annotations — that's
what a model needs to learn progression patterns.

---

## What is this

The model learns to predict the next chord in a progression. A chord is
represented as a single token in a vocabulary of 1,140 entries (95 interval
shapes × 12 root pitch classes) plus one PAD token. Each Hooktheory song
becomes a 1-D stream of chord tokens; the model is a vanilla decoder-only
Transformer trained with next-token cross-entropy.

A music theory model would be a different project. This learns statistical
patterns in Hooktheory's transcription conventions, not functional harmony
or voice leading. The training loop has no distributed support, no mixed
precision, no optimiser schedule beyond linear-warmup-cosine-decay.

---

## Architecture

```
                  ┌───────────────────────────────────────┐
                  │            ChordGPT                  │
                  │                                       │
                  │   tok_emb  + pos_emb                  │
                  │        │                              │
                  │   ┌────┴────────────────────┐         │
                  │   │  N × TransformerBlock   │         │
                  │   │  (pre-norm, residual)   │         │
                  │   │                          │         │
                  │   │  LN → MHA(n_head)        │         │
                  │   │  LN → MLP(4× embd)      │         │
                  │   └────┬────────────────────┘         │
                  │        │                              │
                  │   ln_f → lm_head (weight-tied)        │
                  └───────────────────────────────────────┘
```

Defaults: `n_layer=3`, `n_head=3`, `n_embd=96`, `block_size=16`,
`dropout=0.2`. See [`src/model.py`](src/model.py).

## Chord vocabulary

See [`src/chord_vocab.py`](src/chord_vocab.py).

Each Hooktheory chord dict looks like:

```json
{
  "onset": 0,
  "offset": 2,
  "root_pitch_class": 7,
  "root_position_intervals": [4, 3],
  "inversion": 0
}
```

`root_pitch_class` is the semitone offset from the song's tonic (the data
is in relative / functional key). `root_position_intervals` lists consecutive
semitone gaps above the root.

We collapse each chord to a single token:

```
token = root_pitch_class * 95 + interval_code
```

where `interval_code` is one of:

| range                | meaning                                           |
|----------------------|---------------------------------------------------|
| `0`                  | single note (no intervals)                        |
| `1..21`              | dyad interval (from `musicpy.NAME_OF_INTERVAL`)   |
| `22..82`             | named chord type (maj7, m7, dim7, … from `chordTypes`) |
| `83..94`             | polychord shape (hand-listed; extend `_POLYCHORDS_DICT` as needed) |

Total vocabulary: `95 × 12 = 1,140` plus one PAD token.

### Polyphord coverage

`encode_chord_interval` returns `None` for any chord whose interval
pattern isn't catalogued (either as a `chordTypes` alias tuple or as an
entry in `_POLYCHORDS_DICT`). The tokeniser drops these silently. Pass
`skip_unrecognised=False` to `tokenise_harmonies()` for fail-loud behaviour.

---

## Repository layout

```
src/
  chord_vocab.py   chord dict ↔ token id encoding/decoding
  dataset.py       Hooktheory loader, tokenisation, batch sampler
  model.py         ChordGPT (minGPT-style decoder)
  train.py         training loop with eval, checkpointing, early stopping
scripts/
  prepare_dataset.py   downloads Hooktheory.json.gz
  sample.py            autoregressive sampling from a checkpoint
  evaluate.py          loss / perplexity on a split, plus qualitative samples
tests/
  test_chord_vocab.py  round-trip + boundary tests for the encoder
  test_model.py        forward / backward / generate tests
data/                  Hooktheory.json.gz (gitignored)
cache/                 pickled tokenised datasets (gitignored)
checkpoints/           best.pt (LFS) + train_log.jsonl; final.pt and run.log gitignored
```

## Training

```bash
python -m src.train \
    --steps 8000 \
    --batch-size 128 \
    --block-size 16 \
    --n-layer 3 --n-head 3 --n-embd 96 --dropout 0.2 \
    --lr 3e-4 --warmup 400 --patience 6
```

The script:

1. Loads (and pickles) the Hooktheory train + val splits.
2. Tokenises every chord progression (cached after first run).
3. Trains `ChordGPT` with AdamW, linear warmup, cosine decay.
4. Every `--eval-every` steps estimates train/val loss; saves
   `checkpoints/best.pt` when val improves.
5. Early-stops after `--patience` eval rounds without improvement
   (set to 0 to disable and run the full `--steps` budget).
6. Streams one JSON line per eval into `checkpoints/train_log.jsonl`.

Other flags: `--device`, `--data-path`, `--cache-dir`, `--out-dir`.

### Sizing the model for this dataset

The Hooktheory corpus has ~340K chord tokens. Larger models overfit hard
past ~1k steps without stronger regularization — default `--dropout 0.2`
and `--patience 6` keep the train/val gap under 0.5.

## Sampling

```bash
python scripts/sample.py \
    --checkpoint checkpoints/best.pt \
    --num-samples 8 \
    --max-new-tokens 16 \
    --temperature 0.9 \
    --top-k 20
```

* `--max-seed-tokens N` — each sample gets a random 1..N chord seed from
  a random training song (default 4).
* `--scale N` — transpose the output by N semitones (default 0).
* `--json` — emit machine-readable output.

## Evaluating

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pt \
    --split test \
    --num-batches 50 \
    --show-samples 6 --sample-length 14
```

Prints loss and perplexity on the chosen split, plus sample progressions.

## Limitations

1. **MIDI rendering.** `scripts/harmonize.py` produces token sequences
   and chord labels; emitting `.mid` files (with melody + chord tracks)
   is a one-call `musicpy.write(...)` away but not wired in yet.
2. **No key detection.** The model works in relative pitch.
3. **Small dataset, small model.** The corpus has ~340K chord tokens;
   perplexity plateaus around 14 on the test split.
4. **No duration modelling.** Chords are equally-spaced tokens; the
   Hooktheory `onset`/`offset` durations are ignored.
5. **Input is symbolic only.** `scripts/harmonize.py` accepts a list of
   MIDI pitches; audio input (humming via microphone) needs
   transcription (e.g. Spotify Basic Pitch) on top.

---

## Acknowledgements

* [Hooktheory](https://www.hooktheory.com/)
* [Chris Donahue et al. — sheetsage](https://github.com/chrisdonahue/sheetsage)
* [Rainbow-Dreamer / musicpy](https://github.com/Rainbow-Dreamer/musicpy)
* [Andrej Karpathy / minGPT](https://github.com/karpathy/minGPT)

## License

MIT. The Hooktheory dataset is redistributed under its own terms; fetch it
via `scripts/prepare_dataset.py`.