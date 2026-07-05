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
metrics, melody-only key detection accuracy), 145 unit tests, and a
worked end-to-end demo. On the full Hooktheory test split the
Tonnetz model reaches 94.03 % exact chord-token accuracy and 94.79 %
root-only accuracy; an ablation against the chromatic-pitch baseline
trained on identical data and identical hyperparameters shows a
+0.97 pp exact / +1.00 pp root improvement with a 0.063 lower
validation cross-entropy, while the generated chord transitions are
smoother in Tonnetz space than the training data (mean 2.66 vs 2.73).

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

A handful of public neural systems target melody-to-chord
harmonisation. **AutoHarmonizer** [@wu_autoharmonizer_2023] is the
closest prior art: a Transformer trained on Hooktheory with
conditioning on a manually specified key and a custom
`<KEY_CHANGE>` token. It is published as research code without a
clean CLI or end-to-end MIDI pipeline. **PopMAG** [@ren_popmag_2020]
and **SongMASS** [@sheng_songmass_2021] target melody-to-melody or
lyrics-to-melody rather than melody-to-chord. **BachDuet** and
**Music Transformer** [@huang_music_transformer_2018] are general
music-generation systems without a melody-conditioning interface. The
Hooktheory dataset itself ships with a baseline under `sheetsage/`
[@donahue_sheetsage_2023] that demonstrates training but does not
provide a harmonisation CLI.

`Chord-GPT` differentiates itself on three points: (1) the
Tonnetz-relative chord encoding, which we show empirically is
consistently better than a chromatic-pitch baseline with identical
architecture and training budget; (2) inference-time melody-only key
detection via the Krumhansl-Schmuckler algorithm
[@krumhansl_1986], which lets a user supply a melody in any key and
receive a harmonisation in that key without manual setup; (3) a
self-contained MIDI pipeline that writes a 2-track MIDI (original
melody + generated chord progression) and verifies track alignment.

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
├── tests/                        145 unit tests (pytest)
├── experiments/                  paper-ready evaluation suite
│   ├── scripts/                  six numbered analysis scripts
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
input melody; track 2 carries one chord symbol per bar (most-common
chord token in that bar's 16 frames).

## Frame layout

Each 4/4 bar contributes 33 tokens to the sequence (16 frame pairs
of `(melody, chord)` = 32 tokens, plus a `BAR_TOKEN` separator).
Non-4/4 time signatures (3/4, 6/8) use 12 frames = 25 tokens/bar.
The full song sequence is `(BOS,) + bars × (2·frames_per_bar + 1) + (EOS,)`.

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

Six evaluation scripts under `experiments/scripts/`:

1. `01_full_test_eval.py` — full Hooktheory test split (2 723 songs,
   4 windows/song = 9 740 windows, 1.16 M chord positions).
   Result: **exact ACC 0.9403, root ACC 0.9479**.
2. `02_train_absolute_baseline.py` — re-trains a chromatic-pitch
   baseline with identical architecture and hyperparameters.
3. `03_ablation_eval.py` — head-to-head Tonnetz vs absolute.
   Result: **Δ exact +0.97 pp, Δ root +1.00 pp**.
4. `04_voice_leading.py` — Tonnetz and semitone distance between
   consecutive chord frames; reports all-pair and chord-change
   statistics. Result: model-generated transitions are **smoother in
   Tonnetz space** (mean 2.66) than the ground-truth data (mean 2.73).
5. `05_diversity.py` — distinct-n and self-BLEU-n across 10
   independent samples per song. Result: **distinct-1 = 0.059,
   self-BLEU-2 = 0.30** — coherent but non-degenerate outputs.
6. `06_key_detection_eval.py` — K-S melody-only key detector vs
   Hooktheory annotation on 2 518 test songs.
   Result: **exact tonic ACC 0.483**, **±3 semitone ACC 0.600**;
   error histogram peaks at distance 5 (perfect-fourth rotation).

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