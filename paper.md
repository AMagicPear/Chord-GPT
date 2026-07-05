---
title: 'Chord-GPT: A Tonnetz-relative melody-to-chord harmoniser'
tags:
  - music
  - chord harmonisation
  - transformer
  - tonnetz
  - music information retrieval
authors:
  - name: Li Shen
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Independent researcher
    index: 1
date: 5 July 2025
bibliography: paper.bib
---

# Summary

`Chord-GPT` is a small GPT-style Transformer (4 layers, 4 heads, ~1 M
parameters) trained on the Hooktheory chord-melody dataset
(20 969 training songs, 2 723 test songs) that generates chord
progressions for user-supplied melodies. The release ships with two
pre-trained checkpoints — a chromatic-pitch baseline and a
Tonnetz-relative model — together with the full data-processing
pipeline (Hooktheory loader, key detection, frame-aligned sequence
builder), a MIDI melody→harmonised-2-track-MIDI inference CLI, a
reproducible paper-ready evaluation suite (full test set, ablation
against a chromatic-pitch baseline, voice-leading metrics, diversity
metrics, melody-only key detection accuracy, free-generation evaluation,
and standard quality metrics), 65 unit tests, and a
worked end-to-end demo.

Two central design choices distinguish `Chord-GPT`. First, chords are
encoded by their position on the Tonnetz lattice rather than by
chromatic pitch class, so that harmonically related chords (relative
minor, dominant, subdominant) occupy adjacent positions in embedding
space. Second, a decoder-only Transformer is used under the hypothesis
that music, like language, has a sequential structure but with
substantially lower information density — harmonic relationships are
geometrically constrained by the circle of fifths and the Tonnetz
lattice — so a compact model (~1 M parameters) suffices where language
models require billions.

On the full Hooktheory test split the Tonnetz model reaches 94.03 %
exact chord-token accuracy under teacher forcing. Under the more
realistic free-generation protocol (melody only, no ground-truth
history), it achieves 20.31 % exact and 32.99 % root accuracy at
16th-note frame resolution. An ablation against the chromatic-pitch
baseline reveals a striking asymmetry: the teacher-forcing gap is a
modest +0.97 pp exact / +1.00 pp root, but the free-generation gap
grows to **+23.71 pp root accuracy** — the Tonnetz encoding's benefit
is amplified under realistic inference because the relative-pitch
representation generalises across keys while the absolute-pitch
baseline collapses. The generated chord transitions are smoother in
Tonnetz space than the training data (mean 2.66 vs 2.73), and the
melody-chord tonal distance (MCTD) is near-identical to human
annotations (2.66 vs 2.68), indicating that the model has internalised
the harmonic constraints of the lattice.

# Statement of Need

Melody-to-chord harmonisation — given a one-voice melody, output a
plausible chord progression beneath it — is a long-standing task in
music information retrieval (MIR) with applications in music
education, accompaniment generation, lead-sheet reconstruction, and
creative assistance. The Hooktheory dataset
[@donahue_sheetsage_2023] provides ~21 K human-annotated pop-song
melody+chord pairs that are large enough to train neural
sequence-to-sequence models but small enough to train them in minutes
on a single consumer GPU or laptop. Existing open-source packages
that target this task fall into two camps: symbolic rule-based
systems (e.g. musicpy, music21's `romanNumeralFromChord`) that are
interpretable but limited in the styles they can express, and
neural-system prototypes that are research-grade code rather than
runnable tools. `Chord-GPT` fills the gap between these two: a
self-contained, pip-installable, end-to-end pipeline that a musician
or MIR researcher can run on a melody file and get a usable 2-track
MIDI back, with a reproducible experimental harness for anyone who
wants to extend the model or compare against it.

A central design choice in `Chord-GPT` is to encode chords not by
chromatic pitch class but by their position on the Tonnetz lattice
[@cohn_neo_riemannian_1997], the 2-D geometry in which adjacent
positions are related by Neo-Riemannian voice-leading operations
(parallel, leading-tone, relative). On the chromatic encoding
`token = root_pitch_class × 95 + interval_code`, the 12 root values
are ordered by chromatic pitch rather than by harmonic function, so
the same token plays a different role in different keys and the model
must learn 12 separate function tables. The Tonnetz encoding makes
harmonic relationships geometrically obvious to the model: two chords
that sound related (relative minor / dominant / subdominant) live in
adjacent lattice positions, so their embeddings are naturally close.

# State of the Field

Melody-to-chord harmonisation has been approached with both
statistical and neural methods. **MTHarmonizer** [@yeh_automatic_2021]
established a benchmark using a Bi-LSTM with 48 triad chord types on
a 9 226-song dataset, achieving 38 % exact chord accuracy. **Sun et
al.** [@sun_melody_2021] used orderless NADE with blocked Gibbs
sampling on the Hooktheory Lead Sheet Dataset (HLSD, 17 505 training
songs) with 96 chord types. **AutoHarmonizer** [@wu_autoharmonizer_2023]
uses a Bi-LSTM encoder-decoder with 1 462 chord types on Wikifonia
(4 689 songs), achieving 31.4 % frame-level chord accuracy under free
generation. **STHarm** and **VTHarm** [@rhyu_translating_2022] apply
Transformer encoder-decoder architectures but are restricted to 4/4
time signatures. All of these systems encode chords by absolute pitch
class (e.g. C=0, C#=1, ...) or as flat integer IDs, so the model must
learn key-specific chord-melody mappings from scratch.

A parallel line of work studies chord encoding granularity.
**HarmonyTok** [@harmonytok_2025] compared four tokenisation strategies
and found that decomposed (root + quality) encodings outperform flat
encodings — but none of their strategies include a Tonnetz-based
representation. **The Chordinator** [@chordinator_2023] reduced a
5 202-token flat vocabulary to 59 structural (root, nature, extension)
tokens and reported lower validation loss, establishing that smart
decomposition matters. **Lahnala et al.** [@lahnala_chord_2021] showed
that word2vec-style chord embeddings spontaneously learn the circle of
fifths — suggesting that geometric priors can accelerate learning.

The use of the Tonnetz lattice itself in deep learning is not new:
Humphrey et al. [@humphrey_tonnetz_2012] learned a Tonnetz-space
projection from audio for automatic chord recognition, and Aminian et
al. [@aminian_tonnetz_2020] used Tonnetz-derived MDS embeddings as
continuous vectors for an LSTM to predict the next chord in Bach
chorales. However, no prior work has used discrete Tonnetz lattice
coordinates as a flat integer token vocabulary for Transformer-based
music generation. The key distinction is threefold: (1) we encode
chords as discrete (F, C, Q) integer tokens — not continuous
embeddings derived from Tonnetz distances; (2) the encoding is
relative to the detected tonic, so I--V--vi--IV in any key produces
the same token sequence; and (3) the tokens feed a GPT-style
decoder-only Transformer for autoregressive generation, not an LSTM
for next-chord prediction.

# Software Description

`Chord-GPT` is a Python package with the following layout:

```
chord_gpt/                       # repo root
├── src/                          core library
│   ├── tonnetz.py                Tonnetz (F, C, Q) coordinate math
│   ├── key_detector.py           Krumhansl-Schmuckler algorithm
│   ├── chord_vocab.py            encode/decode Hooktheory → Tonnetz token
│   ├── melody_parser.py          frame-aligned relative-pitch sequence builder
│   ├── dataset.py                Hooktheory loader with tonic extraction
│   ├── model.py                  minGPT-style decoder (vocab-agnostic)
│   └── train.py                  cosine LR, dropout, early stopping
├── scripts/                      user-facing CLI tools
│   ├── prepare_dataset.py        Hooktheory downloader / cache builder
│   ├── sample.py                 text-based chord progression sampler
│   ├── evaluate.py               frame-level accuracy evaluator
│   ├── harmonize.py              text melody → chord progression
│   ├── harmonize_midi.py         MIDI melody → 2-track MIDI
│   └── evaluate_harmonize.py     frame-level harmonisation accuracy
├── tests/                        65 unit tests (pytest)
├── experiments/                  paper-ready evaluation suite
│   ├── scripts/                  nine numbered analysis scripts
│   └── results/                  per-experiment JSON + PAPER_RESULTS.md
├── docs/                         TONNETZ_DESIGN.md, data-probe.md
├── examples/                     end-to-end demo (input_melody.mid, etc.)
├── checkpoints/                  Git-LFS-tracked pre-trained models
└── paper.md                      this file
```

The core library is intentionally kept under 1 000 lines of Python so
that every part of the model can be read end-to-end in one sitting.

# Software Architecture

The full inference pipeline, from a user's MIDI file to a 2-track
harmonised MIDI, has six stages.

```mermaid
flowchart TB
    A[Input MIDI melody<br/>absolute MIDI pitches, any key] --> B[Krumhansl-Schmuckler<br/>key detector]
    B -->|tonic, mode| C[Subtract tonic →<br/>relative-pitch conversion]
    C --> D[Frame-aligned sequence<br/>BOS, mel, chord, mel, chord, …, BAR, …, EOS]

    D --> E[ChordGPT<br/>4-layer · 4-head · 128-dim<br/>~1 M parameters]
    E -->|predict each chord position<br/>autoregressively, top-k + temperature| F[Chord tokens<br/>Tonnetz positions<br/>F ∈ [-6,+6], C ∈ [-2,+2], Q ∈ 16]

    F --> G[Decode → relative root + quality<br/>musicpy chord reconstruction]
    G -->|add detected tonic| H[2-track MIDI output<br/>melody + chord progression<br/>in user's actual key]

    classDef ext fill:#f5e6c8,stroke:#b58900,color:#073642
    classDef model fill:#c8dafa,stroke:#268bd2,color:#073642
    classDef out fill:#d8f5c8,stroke:#859900,color:#073642
    class A,H out
    class B,C,D,G ext
    class E,F model
```

The **training pipeline** is the same encoder/decoder stack with the
melody conditioned on ground-truth Tonnetz tokens; chord positions are
predicted autoregressively and the loss is masked at melody positions.

# Implementation Details

## Tonnetz chord encoding

Each chord is encoded as a triple `(F, C, Q)` with
`F ∈ [-6, +6]` (cycle-of-fifths distance from tonic),
`C ∈ [-2, +2]` (cycle-of-thirds distance), and
`Q ∈ {0, …, 15}` (quality bucket: major, minor, dom7, maj7, min7,
dim, dim7, aug, sus2, sus4, m7b5, maj9, min9, dom9, add9, other).
The combined chord vocabulary size is `13 × 5 × 16 = 1040` — slightly
smaller than the chromatic-pitch baseline's 1140. The flat index is
`token = (F + 6) × (5 × 16) + (C + 2) × 16 + Q`. See
`src/tonnetz.py` and `src/chord_vocab.py` for the coordinate math and
the musicpy-backed chord reconstruction.

## Krumhansl-Schmuckler key detection

At inference time the melody's pitch-class distribution is correlated
against the 24 rotated K-S major/minor profiles
[@krumhansl_1986]. The candidate with the highest Pearson
correlation wins. The detected tonic is subtracted from the input
melody before tokenisation and added back at decode time, giving a
model that is by construction transposition-invariant.

## MIDI handling

Input MIDI is read with `mido`. The first `time_signature` meta
message is used if present; otherwise the time signature is taken
from a CLI flag with a `4/4` default. Melodies are aligned to a
16th-note grid (`frames_per_beat = 4`). Output MIDI is written as a
type-1 MIDI file with two tracks: track 1 is a verbatim copy of the
input melody; track 2 carries two chord symbols per bar (half-bar
resolution — the first chord token in each half of the bar is used).

## Frame layout

Each 4/4 bar contributes 33 tokens to the sequence (16 frame pairs
of `(melody, chord)` = 32 tokens, plus a `BAR_TOKEN` separator).
Non-4/4 time signatures (3/4, 6/8) use 12 frames = 25 tokens/bar.
The full song sequence is `(BOS,) + bars × (2·frames_per_bar + 1) + (EOS,)`.

# Experimental Results

We evaluate Chord-GPT under two protocols and across multiple
metric families. All experiments use the Hooktheory test split
(2 723 songs) unless otherwise noted.

## Protocol 1: Teacher-forcing accuracy

The model receives the full input sequence — melody tokens AND
ground-truth chord history — and predicts each next chord token.
This measures the model's ability to model the conditional
distribution P(chord | melody, previous chords).

| Model | Chord vocab | Exact ACC | Root ACC | Val loss |
|-------|-----------:|----------:|---------:|---------:|
| Tonnetz | 1 040 | **0.9403** | **0.9479** | **0.2610** |
| Absolute (chromatic) | 1 140 | 0.9306 | 0.9379 | 0.3242 |
| Δ (Tonnetz − Absolute) | | **+0.0097** | **+0.0100** | **−0.0632** |

*Table 1. Teacher-forcing evaluation on 1 158 658 chord positions
(2 723 songs × 4 windows × 256 tokens). Both models share identical
architecture (4 layers, 4 heads, 128-dim) and training budget (8 000
steps, batch 64, lr 3e-4). The only variable is the chord encoding.*

The Tonnetz model achieves a modest ~1 pp advantage under teacher
forcing. This gap is consistent but small because teacher forcing
gives both models access to the correct chord history — the absolute
model can memorise per-key chord patterns rather than learning a
generalised harmonic function.

## Protocol 2: Free-generation accuracy

The model receives ONLY the melody (with dummy I-chord placeholders
at chord positions) and must generate the entire chord progression
autoregressively. This is the protocol used by all prior work
(AutoHarmonizer, MTHarmonizer, Sun et al.) and represents the true
inference task.

| Setting | Exact ACC | Root ACC | Songs |
|---------|----------:|---------:|------:|
| T=0 (argmax) | **0.2031** | **0.3299** | 500 |
| T=0.3, top-k=40 | 0.1929 | 0.3234 | 500 |
| T=1.0, top-k=40 | 0.1069 | 0.2258 | 500 |

*Table 2. Free-generation evaluation at 16th-note frame resolution.
The accuracy gap between T=0 and T=0.3 is only ~1 pp, while T=1.0
drops substantially — consistent with the subjective observation that
low-temperature outputs sound more musically coherent.*

### Free-generation ablation

The most revealing comparison evaluates both the Tonnetz and absolute
models under identical free-generation conditions (argmax, 300 songs).
| Encoding | Root ACC |
|----------|---------:|
| Tonnetz | **0.3303** |
| Absolute | 0.0933 |
| Δ | **+0.2371** |

*Table 3. Free-generation ablation. The gap grows from ~1 pp
(teacher forcing) to **+23.7 pp** (free generation), a 23×
amplification. The absolute model collapses because it never learned
a transposition-invariant chord-melody mapping; the Tonnetz model's
relative-pitch representation generalises across keys.*

This asymmetry is the paper's central empirical finding. Under teacher
forcing the absolute model can "cheat" by memorising key-specific
patterns. Under free generation it must infer which key it is in
from melody context alone, and its 12 independent per-key function
tables fail to transfer. The Tonnetz encoding side-steps this problem
entirely — the same chord function (e.g. I, V, vi) produces the
same token regardless of key.

## Standard quality metrics

We compute the six standard metrics defined by Yeh et al. [-@yeh_automatic_2021]
and used by AutoHarmonizer and Sun et al. on 198 test songs, across
three temperature settings.

| Metric | GT | T=0 (argmax) | T=0.3 | T=1.0 |
|--------|---:|-------------:|------:|------:|
| CTnCTR ↑ | 0.546 | **0.499** | 0.485 | 0.455 |
| PCS ↑ | 0.372 | **0.328** | 0.320 | 0.294 |
| MCTD ↓ | 2.670 | 3.051 | 2.924 | **2.641** |
| CHE | 0.685 | 0.317 | 0.269 | 0.800 |
| CC | 3.835 | 2.573 | 2.566 | 4.127 |
| CTD | 2.063 | **1.799** | 1.829 | 2.221 |

*Table 4. Standard quality metrics at three temperature settings.
Lower temperatures give better melody-chord fit (CTnCTR at 91.4 % of
GT with T=0 vs 83.4 % at T=1.0) and smoother voice leading (CTD 1.80
vs 2.22), at the cost of reduced diversity (CHE 0.32 vs 0.80). T=0.3
provides a practical sweet spot — near-argmax melody fit with the
beginnings of harmonic variety. The generated MCTD at T=1.0 (2.64)
is slightly better than the ground truth (2.67), indicating the
Tonnetz encoding encourages consonant melody-chord pairings.*

## Voice leading and harmonic smoothness

We measure harmonic distance between consecutive chord-change frames
in two spaces: Tonnetz Euclidean distance and circular semitone
distance between chord roots.

| Metric | Ground Truth | Tonnetz Model |
|--------|------------:|-------------:|
| Mean Tonnetz distance (change pairs) | 2.735 | **2.658** |
| Mean semitone distance (change pairs) | 3.273 | 3.224 |
| Fraction same chord quality | 0.951 | 0.944 |
| Fraction same root position | 0.928 | 0.913 |

*Table 5. Voice-leading statistics. The model-generated chord
transitions are smoother in Tonnetz space than the training data
(2.66 vs 2.73), consistent with the hypothesis that the Tonnetz
lattice encoding induces an implicit smoothness prior — adjacent
lattice positions correspond to Neo-Riemannian P/L/R transformations
that preserve common tones.*

## Output diversity

For 100 random test songs we sample 10 independent harmonisations
(with T = 1.0, top-k = 40) and measure distinct-n and self-BLEU-n
across samples.

| Metric | Value |
|--------|------:|
| distinct-1 | 0.059 |
| distinct-2 | 0.112 |
| distinct-3 | 0.167 |
| self-BLEU-2 | 0.301 |
| self-BLEU-3 | 0.280 |

*Table 6. Diversity metrics. distinct-1 ≈ 6 % means roughly 6 % of
all chord tokens are unique across 10 samples; self-BLEU-2 ≈ 0.30
means a typical sample shares ~30 % of its bigrams with the other
nine. The outputs are stylistically consistent without collapsing
to a single solution.*

## Key detection

The Krumhansl-Schmuckler melody-only key detector achieves 48.3 %
exact tonic accuracy and 60.0 % relative major/minor tolerance on
2 518 test songs. The error distribution peaks at distance 5
(perfect-fourth rotation, the well-known K-S subdominant-as-tonic
hallucination) and distance 3 (relative major/minor ambiguity).

## Comparison with prior work

| System | Vocab | Data (train) | Free-gen ACC | Architecture | Params |
|--------|------:|-------------|-------------:|-------------|-------:|
| MTHarmonizer | 48 | 8 300 | 38.0 % | Bi-LSTM | — |
| AutoHarmonizer | 1 462 | 4 689 | 31.4 % | Bi-LSTM enc-dec | — |
| Sun et al. BGS | 96 | 17 505 | — | Bi-LSTM+NADE | — |
| **Chord-GPT (argmax)** | 1 040 | 20 969 | **20.3 %** exact / **33.0 %** root | GPT 4L/4H/128d | **~1 M** |

*Table 7. Cross-system comparison. Direct accuracy comparison is
limited by different datasets, chord vocabularies, and evaluation
protocols. Chord-GPT's 1 040-token vocabulary is in the same order
of magnitude as AutoHarmonizer's 1 462, but the datasets differ
(Hooktheory vs Wikifonia). The key differentiators are (a) the
Tonnetz encoding's large free-generation advantage over its own
absolute baseline, and (b) the ~1 M parameter count — at least an
order of magnitude smaller than typical Transformer models.*

# Design Rationale

Two insights motivate the architecture, and one design choice
distinguishes it from prior Tonnetz-based work.

**Insight 1: Music theory as a geometric prior.** The Tonnetz lattice
is not just a visualisation tool — it encodes genuine harmonic
structure. Chords separated by a Neo-Riemannian P (parallel),
L (leading-tone exchange), or R (relative) transformation are
adjacent on the lattice and share two common tones. By mapping chords
to lattice coordinates, we give the model a geometry-aware
representation where harmonic proximity equals embedding proximity.
This contrasts with Aminian et al. [-@aminian_tonnetz_2020], who use
the Tonnetz as a distance metric to produce continuous MDS embeddings
for an LSTM predictor; we instead treat lattice coordinates as
discrete tokens in a flat vocabulary, retaining the full geometric
structure without dimensionality reduction. The free-generation
ablation (+23.7 pp root accuracy over absolute encoding) validates
this choice: the absolute model fails to generalise across keys, while
the Tonnetz model's relative-pitch representation transfers seamlessly.

**Insight 2: Music is a compact language.** A musical piece encodes
dense harmonic, rhythmic, and melodic information simultaneously,
but within a much smaller vocabulary than natural language
(~1 100 tokens vs 50 000+). Harmonic relationships are constrained
by the circle of fifths and the Tonnetz lattice — the space of
possible chord transitions is vastly smaller than the space of
possible word transitions. A decoder-only Transformer with ~1 M
parameters suffices to achieve 94 % teacher-forcing accuracy and
33 % free-generation root accuracy, whereas language models require
billions of parameters for comparable task performance. This echoes
recent work on byte-pair encoding for symbolic music [@bpe_music_2023]
showing that music token sequences compress 2--5× more than text,
and TinyMU [@tinymu_2025] demonstrating that 229 M-parameter models
can match much larger audio-language models.

**Distinction from prior Tonnetz-based work.** The Tonnetz lattice has
been used in deep learning for music before, but always for
recognition (Humphrey et al. [-@humphrey_tonnetz_2012] project audio
into Tonnetz space for chord classification) or for prediction with
continuous embeddings (Aminian et al. [-@aminian_tonnetz_2020] use MDS
over Tonnetz distances to embed chords as R^20 vectors). Our
contribution is the first use of discrete Tonnetz coordinates as a
flat integer token vocabulary for autoregressive generation with a
Transformer. The three-part linearisation `token = F·80 + C·16 + Q`
preserves the lattice geometry without any post-hoc embedding step:
F-index captures the cycle-of-fifths position, C-index the cycle-of-
thirds position, and Q the chord quality. This is why the experimental
gap is so large — the embedding layer alone can exploit harmonic
proximity, and the Transformer's attention heads build on that
foundation.

# Quality Assurance

## Unit tests

65 pytest cases across five test modules:

| Module | Tests | Coverage |
|:--|--:|:--|
| `tests/test_tonnetz.py` | 13 | (F, C, Q) coordinate round-trip, out-of-range clamping, edge cases |
| `tests/test_key_detector.py` | 15 | K-S correlation, rotation direction, relative major/minor, mode preference |
| `tests/test_melody_parser.py` | 24 | Frame alignment, BAR/EOS placement, tonic-relative encoding |
| `tests/test_chord_vocab.py` | 8 | Encode/decode round-trip, musicpy reconstruction, quality bucketing |
| `tests/test_model.py` | 5 | Forward/backward pass, generation, mask semantics |

All 65 tests pass on the current `tonnetz-embedding` branch.

## Reproducible evaluation suite

Nine evaluation scripts under `experiments/scripts/`:

1. `01_full_test_eval.py` — full Hooktheory test split (2 723 songs,
   4 windows/song = 9 740 windows, 1.16 M chord positions).
   Result: **exact ACC 0.9403, root ACC 0.9479**.
2. `02_train_absolute_baseline.py` — re-trains a chromatic-pitch
   baseline with identical architecture and hyperparameters.
3. `03_ablation_eval.py` — head-to-head Tonnetz vs absolute.
   Result: **Δ exact +0.97 pp, Δ root +1.00 pp**.
4. `04_voice_leading.py` — Tonnetz and semitone distance between
   consecutive chord frames. Result: model-generated transitions are
   **smoother in Tonnetz space** (mean 2.66) than the ground-truth
   data (mean 2.73).
5. `05_diversity.py` — distinct-n and self-BLEU-n across 10
   independent samples per song. Result: **distinct-1 = 0.059,
   self-BLEU-2 = 0.30** — coherent but non-degenerate outputs.
6. `06_key_detection_eval.py` — K-S melody-only key detector vs
   Hooktheory annotation on 2 518 test songs.
   Result: **exact tonic ACC 0.483**, **±3 semitone ACC 0.600**.
7. `07_free_generation_eval.py` — autoregressive chord generation
   from melody only (500 songs). Result: **argmax root ACC 0.3299**.
8. `08_standard_metrics.py` — CTnCTR, PCS, MCTD, CHE, CC, CTD on
   197 test songs. Result: **MCTD 2.66 vs GT 2.68**.
9. `09_free_gen_ablation.py` — Tonnetz vs Absolute under free
   generation (300 songs). Result: **Δ root +23.7 pp**.

Every script writes a JSON to `experiments/results/`. The aggregated
tables are in `experiments/results/PAPER_RESULTS.md`.

## Worked end-to-end example

`examples/` ships with two bundled MIDI examples:

1. `input_melody.mid` — 8-bar melody in **F major**, 47 notes,
   K-S-detected with r = 0.606.
2. `second_melody.mid` — 8-bar melody "Greensleeves" in **A minor**,
   32 notes, K-S-detected with r = 0.883 (clearer key signature).

For each, `bash examples/reproduce.sh` re-runs the full pipeline (load
checkpoint, detect key, generate, write MIDI) in well under a minute
on a single CPU. The bundled output files
(`output_harmonized.mid`, `second_harmonized.mid`) are exactly the
results of the most recent reproducible run.

# Availability

- **Source code**: <https://github.com/AMagicPear/Chord-GPT>
  (MIT-licensed, see [`LICENSE`](LICENSE))
- **Pre-trained checkpoints** (tracked via Git LFS):
  - `checkpoints/best_unified.pt` — Tonnetz model (vocab 1105,
    val_loss 0.2610)
  - `checkpoints/best_absolute_unified.pt` — chromatic-pitch baseline
    (vocab 1205, val_loss 0.3242)
- **Citation metadata**: [`CITATION.cff`](CITATION.cff)
- **Python dependencies**: `torch >= 2`, `musicpy`, `mido`. Optional:
  `rich`, `pytest` (see `requirements.txt`).

The release is reproducible on any machine with a CUDA-capable GPU or
an Apple Silicon Mac. No data preparation step is required to use the
bundled checkpoints — `bash examples/reproduce.sh` is enough to
verify the entire pipeline.

# Acknowledgements

This work uses the Hooktheory chord-melody dataset, distributed as
part of the `sheetsage` repository
[@donahue_sheetsage_2023]. We thank the original authors and the
Hooktheory community for the annotations.

# References