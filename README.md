# ChordGPT

A small GPT-style Transformer that learns chord progressions from the
[Hooktheory](https://www.hooktheory.com/) sheet-music corpus.

> **Status (2026-07):** training pipeline + sampling + chord encoder are all
> working end-to-end on CPU / MPS / CUDA. The model is intentionally tiny
> (~280K params by default) so the whole thing fits on a laptop. A
> pretrained checkpoint is committed via Git LFS — see
> [Pretrained checkpoint](#pretrained-checkpoint).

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
```

The default device is auto-selected (CUDA → MPS → CPU).

---

## Pretrained checkpoint

A pretrained `checkpoints/best.pt` is committed to the repo via
[Git LFS](https://git-lfs.github.com/). The file is ~1.7 MB; only the
LFS pointer lives in the git tree, so the repo stays small.

**First-time setup on a new machine** (one-time per machine):

```bash
brew install git-lfs      # or apt-get install git-lfs
git lfs install
git lfs pull              # downloads the actual blob for best.pt
```

**Try it without retraining**:

```bash
# Sample from the committed checkpoint
python scripts/sample.py --num-samples 8 --max-new-tokens 16 --top-k 20

# Evaluate on the test split
python scripts/evaluate.py --split test --num-batches 50
```

**Checkpoint details** (~280K params):

| field          | value                                   |
|----------------|-----------------------------------------|
| n_layer        | 3                                       |
| n_head         | 3                                       |
| n_embd         | 96                                      |
| block_size     | 16                                      |
| dropout        | 0.2                                     |
| training steps | 8000 (with `--patience 6` early stop)   |
| val loss       | 2.60                                    |
| test perplexity | 13.44                                  |

The full training curve is in `checkpoints/train_log.jsonl`.

---

## What is this

The model learns to predict the next chord in a progression. A chord is
represented as a single token in a vocabulary of 1,140 entries (95 interval
shapes × 12 root pitch classes) — plus one reserved PAD token. Each
Hooktheory song becomes a 1-D stream of chord tokens, and the model is a
vanilla decoder-only Transformer trained with next-token cross-entropy.

Generation is plain autoregressive sampling with optional top-k filtering
and temperature scaling.

## What this is not

This is **not** a music theory model. It learns statistical patterns in
Hooktheory's transcription conventions, not functional harmony or voice
leading. Output progressions may sound smooth or may not — that's the
research question.

This is also not a production system. The training loop has no
distributed support, no mixed precision (works fine without it on MPS),
and no fancy optimiser schedule beyond linear-warmup-cosine-decay.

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

Defaults tuned for the dataset size: `n_layer=3`, `n_head=3`, `n_embd=96`,
`block_size=16`, `dropout=0.2`. ~280K trainable params. Larger configs
overfit hard — see "Sizing the model for this dataset" below.

See [`src/model.py`](src/model.py).

## Chord vocabulary

See [`src/chord_vocab.py`](src/chord_vocab.py) for the full mapping.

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
is in *relative* / functional key). `root_position_intervals` is a list of
consecutive semitone gaps above the root.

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
entry in `_POLYCHORDS_DICT`). The default tokeniser drops such chords
silently — that biases the dataset toward more common shapes, which is
usually fine. To force a fail-loud behaviour, pass `skip_unrecognised=False`
to `tokenise_harmonies()` in [`src/dataset.py`](src/dataset.py).

---

## Repository layout

```
src/
  chord_vocab.py   chord dict ↔ token id encoding/decoding
  dataset.py       Hooktheory loader, tokenisation, batch sampler
  model.py         ChordGPT (minGPT-style decoder)
  train.py         training loop with eval, checkpointing, early stopping
scripts/
  prepare_dataset.py   downloads Hooktheory.json.gz into ./data/
  sample.py            autoregressive sampling from a checkpoint
  evaluate.py          loss / perplexity on a split, plus qualitative samples
tests/
  test_chord_vocab.py  round-trip + boundary tests for the encoder
  test_model.py        forward / backward / generate tests
data/                  Hooktheory.json.gz lives here (gitignored)
cache/                 pickled tokenised datasets (gitignored)
checkpoints/           saved model weights + train log (gitignored)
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
4. Every `--eval-every` steps it estimates train/val loss and saves
   `checkpoints/best.pt` when val loss improves.
5. **Early-stops** after `--patience` eval rounds without improvement
   (set to 0 to disable and run the full `--steps` budget).
6. Always writes `checkpoints/final.pt` at the end.
7. Streams one JSON line per eval into `checkpoints/train_log.jsonl`.

Useful flags: `--device cpu`, `--data-path`, `--cache-dir`, `--out-dir`.

### Sizing the model for this dataset

The Hooktheory corpus is small (~340K chord tokens after tokenisation). A
~600K-parameter model trained for ~10k steps reaches val loss ≈ 2.6, which
corresponds to a test perplexity of ~14 (the model picks from ~14 plausible
chords at each step). Larger models overfit hard past ~1k steps without
stronger regularization — default `--dropout 0.2` and `--patience 6` keep the
gap between train and val loss under 0.5.

## Sampling

```bash
python scripts/sample.py \
    --checkpoint checkpoints/best.pt \
    --num-samples 8 \
    --max-new-tokens 16 \
    --temperature 0.9 \
    --top-k 20
```

* `--seed-tokens N` primes each sample with the first N chords of a random
  training song (good for "continue this progression" demos).
* `--scale N` transposes every output chord by N semitones (default 0 = C
  as a synthetic root).
* `--json` emits machine-readable output for piping into other tools.

## Evaluating

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pt \
    --split test \
    --num-batches 50 \
    --show-samples 6 --sample-length 14
```

Prints loss and perplexity on the chosen split, plus a few generated
progressions for qualitative eyeballing.

## Limitations

1. **No melody conditioning.** The original project README sketched
   encoder–decoder cross-attention over melody; none of that exists here.
2. **No key detection.** The model works in relative pitch (the way
   Hooktheory is annotated) — output is meaningless without picking a key.
3. **Small dataset, small model.** The corpus has ~340K chord tokens; a
   ~600K-param GPT is at the upper end of what generalises well. Perplexity
   plateaus around 14 on the test split.
4. **No duration modelling.** Chords are treated as equally-spaced tokens;
   the original Hooktheory `onset`/`offset` durations are ignored.
5. **No MIDI render.** `scripts/evaluate.py` reports loss / perplexity and
   prints samples, but doesn't emit `.mid` files. Adding `musicpy.write(...)`
   on top of `decode_chord` would close this gap.

---

## Acknowledgements

* [Hooktheory](https://www.hooktheory.com/) — for the dataset and the
  underlying transcription conventions.
* [Chris Donahue et al. — sheetsage](https://github.com/chrisdonahue/sheetsage)
  for distributing the JSON in a model-ready format.
* [Rainbow-Dreamer / musicpy](https://github.com/Rainbow-Dreamer/musicpy)
  for the chord-type detection that powers our encoder.
* [Andrej Karpathy / minGPT](https://github.com/karpathy/minGPT) for the
  architectural template.

## License

MIT. The Hooktheory dataset itself is redistributed under its own terms;
fetch it via `scripts/prepare_dataset.py`.