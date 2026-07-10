# Chord-GPT: A Tonnetz-Relative Melody-to-Chord Harmoniser

## Authors

- [Perry Shen](https://orcid.org/0009-0003-8626-5885) — School of
  Computer Science & Technology, Soochow University, Suzhou, China.
  Contact: <20265227115@stu.suda.edu.cn>.

## Summary

`Chord-GPT` is a small open-source Python toolkit that learns chord
progressions from the Hooktheory chord-melody dataset (~21,000 pop
songs) and harmonises user-supplied melodies in their actual musical
key. The system centres on a Tonnetz-based chord tokenisation scheme
in which every chord is encoded as a discrete position on a
two-dimensional harmonic lattice rather than as an absolute pitch
class. This geometry-aware vocabulary is paired with a compact
(~1 M parameter) GPT-style decoder-only Transformer that is small
enough to train in minutes on a single GPU. The repository ships
with a complete inference pipeline (MIDI input, Krumhansl-Schmuckler
key detection, autoregressive chord generation, and 2-track MIDI
output), **69 unit tests** across the encoding / key-detection /
vocabulary / model subsystems, **9 reproducible evaluation scripts**
that re-derive the headline accuracy / voice-leading / diversity
numbers from the two pre-trained checkpoints, and **12 additional
visualisation and analysis scripts** that produce publication-
quality figures for the paper. The software is released under the
MIT license with archived releases on Zenodo (DOI: [TODO: Zenodo
DOI after upload]).

## Statement of Need

Researchers and educators who work with melody-to-chord harmonisation
— a task with applications in music education, lead-sheet
reconstruction, accompaniment prototyping, and computational music
analysis — currently lack a single lightweight reference
implementation that (a) is small enough to inspect and modify, (b)
trains end-to-end on a publicly available chord-melody corpus in
minutes rather than days, and (c) operates in the user's musical
key rather than the model's implicit key. The closest prior systems
each miss at least one of these properties. The Hooktheory dataset
[@donahue_sheetsage_2023] is the standard corpus for this task,
but published models trained on it (AutoHarmonizer
[@wu_autoharmonizer_2023], MTHarmonizer [@yeh_automatic_2021], the
orderless NADE of Sun et al. [@sun_melody_2021]) are large
Bi-LSTM / Transformer encoder-decoders with tens of millions of
parameters and chord vocabularies ordered by chromatic pitch —
vocabularies that bake in a 12-way key ambiguity and require the
model to learn 12 independent copies of every harmonic function.
These systems are also difficult to install, lack public releases
of their training scripts, and do not include key detection.

`Chord-GPT` fills this gap by providing a self-contained Python
package (~3 k lines of source) with the following properties:

- **Small and inspectable.** The model is a 4-layer / 4-head
  / 128-dimensional Transformer (~967 k parameters) implemented in
  ~150 lines of PyTorch. Training completes in approximately three
  minutes on an NVIDIA A800 GPU.
- **Tonnetz-aware by design.** Chord tokens are positions on the
  Tonnetz lattice, which makes harmonic proximity equal token
  proximity and gives the embedding layer a geometry-aware prior.
  The vocabulary has 1,040 chord tokens but the same I-V-vi-IV
  progression in any key produces the same token sequence.
- **Key-aware at inference time.** A Krumhansl-Schmuckler key
  detector identifies the user's tonic from the melody alone; the
  pipeline then re-anchors the generated relative chord progression
  to that key before writing MIDI.
- **Fully reproducible.** 21 evaluation and visualisation scripts
  re-derive every table and figure in the companion ISMIR paper
  [@shen_chord_gpt_ismir] from the two released checkpoints
  (`best_unified.pt` and `best_absolute_unified.pt`). 69 unit tests
  verify the coordinate math, key detector, vocabulary encoding, and
  model forward / backward / generation shapes.
- **Task-grounded evaluation suite.** Beyond aggregate
  distribution-similarity metrics, the release includes a script
  that, for every test melody, computes (a) the proportion of
  melody notes that are chord tones of the model's generated chord
  and (b) the voice-leading smoothness of the *actually generated*
  progression. These task-conditioned metrics are more faithful to
  the end-user experience than aggregate transition-distribution
  statistics, and we recommend that downstream melody-to-chord
  systems report them as standard practice.

We see three primary downstream uses. First, **researchers** can
use the code as a baseline against which to compare new
chord-encoding or tokenisation schemes (the absolute-pitch model is
released alongside the Tonnetz model precisely to support such
ablation studies). Second, **music-IR educators** can use the
inference pipeline as a teaching tool — the Tonnetz visualisations
in `docs/TONNETZ_DESIGN.md` and the generated figures in
`experiments/results/` make the connection between harmonic
function and lattice geometry concrete. Third, **creative-coding
practitioners** can plug the model into MIDI-based composition
workflows via the `scripts/harmonize_midi.py` CLI.

## State of the Field

The chord-melody harmonisation task has a roughly fifteen-year
history, with neural approaches emerging around 2017.

### Pre-neural systems

Early work used probabilistic context-free grammars and metrical
Markov models to capture controllable chord generation. These
rule-based systems are expressive but limited in the harmonic
vocabulary they can cover.

### Neural melody-to-chord systems

The first neural system was CGSM [@lim_cgsm_2017], a Bi-LSTM
generating 24 triad types at one-chord-per-bar resolution.
MTHarmonizer [@yeh_automatic_2021] established a benchmark with a
Bi-LSTM on 48 triad types across a 9,226-song dataset, reporting
38 % exact chord accuracy. Sun et al. [@sun_melody_2021]
introduced orderless NADE with blocked Gibbs sampling on the
Hooktheory Lead Sheet Dataset (HLSD, 17,505 training songs) and
introduced the six quality metrics (CTnCTR, PCS, MCTD, CHE, CC,
CTD) that are now standard for the task. STHarm and VTHarm
[@rhyu_translating_2022] applied Transformer encoder-decoder
architectures but are restricted to 4/4 time signatures.
AutoHarmonizer [@wu_autoharmonizer_2023] is the closest prior
system to ours: a Bi-LSTM encoder-decoder with 1,462 chord types
trained on Wikifonia (4,689 songs), achieving 31.4 % frame-level
chord accuracy under free generation with controllable harmonic
density via gamma sampling. AutoHarmonizer accepts manually
specified key and time signature information; our system
auto-detects both.

### Chord tokenisation

How chords are represented as model inputs significantly affects
performance. HarmonyTok [@harmonytok_2025] systematically compared
four tokenisation strategies (full chord symbols, decomposed
root+quality, pitch-class sets, root-designated pitch-class sets)
for Transformer-based harmonisation and found that decomposed
encodings consistently outperformed flat encodings. The
Chordinator [@chordinator_2023] reduced a 5,202-token flat
vocabulary to 59 structural tokens and reported lower validation
loss. Lahnala et al. [@lahnala_chord_2021] showed that word2vec-style
chord embeddings spontaneously learn the circle of fifths,
suggesting that geometric priors can accelerate learning.
Critically, none of these prior works include a Tonnetz-based
representation — the possibility of encoding chords as lattice
coordinates was not explored.

### Tonnetz-based deep learning

The Tonnetz lattice has been used in two prior deep learning
contexts, neither of which involves discrete tokenisation for
generative Transformers. Humphrey et al. [@humphrey_tonnetz_2012]
learned a Tonnetz-space transform from audio chromagrams for
automatic chord recognition (a discriminative task, not generation).
Aminian et al. [@aminian_tonnetz_2020] used the Tonnetz lattice
as a distance metric: they computed shortest-path distances
between chords on the lattice, applied MDS to produce continuous
20-dimensional embeddings for 529 chord types, and fed these to a
2-layer LSTM for next-chord prediction in Bach chorales (50.4 %
accuracy). Their approach uses the Tonnetz for *continuous*
embeddings in a *predictive* LSTM; ours uses the Tonnetz for
*discrete* tokens in a *generative* Transformer. The
three-component linearisation `F · 80 + C · 16 + Q` that we
introduce has, to our knowledge, no precedent in the literature.

## Software Design

### Tonnetz-based chord encoding

Chord-GPT's defining design decision is to encode chords as
positions on the Tonnetz lattice rather than as chromatic pitch
classes. Each chord is decomposed into three coordinates relative
to the song's tonic:

- `F ∈ [-6, +6]`: cycle-of-fifths position
- `C ∈ [-2, +2]`: cycle-of-thirds position
- `Q ∈ {0, ..., 15}`: chord quality bucket (major, minor, dom7,
  maj7, min7, dim, dim7, aug, sus2, sus4, m7b5, maj9, min9, dom9,
  add9, other)

These are linearised into a flat integer token via
`token = (F+6) · 80 + (C+2) · 16 + Q`, producing a vocabulary of
1,040 chord tokens. Because the coordinates are tonic-relative,
a I-V-vi-IV progression in any key produces exactly the same
token sequence. The implementation lives in `src/tonnetz.py`
(13 tests on coordinate math) and `src/chord_vocab.py`
(8 tests on chord encode / decode round-trips). The lattice is
visualised in `experiments/results/tonnetz_grid_ivvi.png` (see
`docs/TONNETZ_DESIGN.md` for the full design rationale) where the
C-major I-IV-V-I progression traces a small triangle.

### Frame-aligned sequence representation

Songs are tokenised at a 16th-note frame resolution: each 4/4 bar
contributes 33 tokens (16 melody frames + 16 chord frames + 1
BAR-token separator). Time signatures other than 4/4 (3/4, 6/8)
use 12 frames per bar. Melody pitch classes are encoded relative
to the detected tonic. The implementation lives in
`src/melody_parser.py` (24 tests).

### Model architecture

Chord-GPT uses a standard GPT-style decoder-only Transformer
based on Karpathy's minGPT. The configuration is intentionally
compact:

| Parameter | Value |
|:--|:--|
| Layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Feed-forward dimension | 512 |
| Vocabulary size | 1,105 (Tonnetz) / 1,205 (absolute baseline) |
| Block size | 256 tokens |
| Dropout | 0.2 |
| Total parameters | 967,552 |

The model uses pre-norm Transformer blocks, GELU activation, and
weight tying between the token embedding and the output projection.
PyTorch's `scaled_dot_product_attention` selects FlashAttention or
memory-efficient kernels automatically on supported hardware.

### Key detection and inference pipeline

At inference time, the melody's key is unknown. Chord-GPT applies
the Krumhansl-Schmuckler algorithm [@krumhansl_1986]: the
melody's duration-weighted pitch-class histogram is correlated
against the 24 canonical K-S major and minor profiles, each
rotated to a candidate tonic, and the highest-correlation
candidate is selected. The full inference pipeline is:

1. Read input MIDI, extract melody pitches with `mido`.
2. Detect key via K-S correlation → tonic, mode.
3. Subtract tonic from melody pitch classes to obtain relative
   pitches.
4. Build frame-aligned sequence with dummy I-chord placeholders.
5. Run autoregressive generation: at each chord position, the
   model predicts the next token using the melody context and
   previously generated chords. Top-k filtering and temperature
   sampling control output diversity.
6. Decode chord tokens to `musicpy` chord objects by adding the
   detected tonic back, producing absolute-pitch MIDI notes.
7. Write a 2-track MIDI file: track 1 carries the original melody
   verbatim; track 2 carries the generated chord progression at
   half-bar resolution.

The K-S detector is implemented in `src/key_detector.py`
(19 tests on the algorithm).

## Quality Control

The repository ships with **69 unit tests** across the encoding
subsystems and **21 reproducible scripts** that produce every
reported number and figure.

### Test suite

| Test module | Tests | What it verifies |
|:--|--:|:--|
| `tests/test_tonnetz.py` | 13 | Coordinate math: `(F, C, Q)` linearisation, lattice neighbours, edge cases |
| `tests/test_key_detector.py` | 19 | K-S algorithm: correlation profiles, rotation, tie-breaking, mode detection |
| `tests/test_melody_parser.py` | 24 | Frame alignment, relative-pitch parsing, multi-metre handling |
| `tests/test_chord_vocab.py` | 8 | Encode/decode round-trips, interval signatures, quality buckets |
| `tests/test_model.py` | 5 | Forward, backward, generate shapes, length cap |

### Reproducible evaluation and visualisation scripts

The 21 scripts under `experiments/scripts/` are numbered 01–21.
The first nine re-derive the headline evaluation numbers from the
two released checkpoints. Scripts 10–21 produce the publication-
quality figures and additional analyses (loss curves, Tonnetz
visualisations, inference-pipeline diagram, model architecture,
chord-transition heatmaps, temperature sensitivity, task-grounded
chord-melody fit, and a Manim key-transposition animation):

| Script | Re-derives / produces |
|:--|:--|
| `01_full_test_eval.py` | Teacher-forcing full-test accuracy |
| `02_train_absolute_baseline.py` | Re-trains the absolute-pitch baseline |
| `03_ablation_eval.py` | Free-generation ablation |
| `04_voice_leading.py` | Voice-leading statistics |
| `05_diversity.py` | Diversity metrics |
| `06_key_detection_eval.py` | Key detection accuracy |
| `07_free_generation_eval.py` | Free-generation accuracy |
| `08_standard_metrics.py` | Six standard quality metrics |
| `09_free_gen_ablation.py` | Free-generation ablation (full vs teacher-forced) |
| `10_plot_loss_curves.py` | Loss-curve figure |
| `11_plot_tonnetz_grid.py` | Tonnetz lattice figure (with chord labels) |
| `12_plot_voice_leading.py` | Voice-leading comparison figure |
| `13_plot_pipeline.py` | Inference-pipeline diagram |
| `14_plot_architecture.py` | Model-architecture diagram |
| `15_plot_chord_transitions.py` | Chord-transition heatmaps |
| `16_tonnetz_animation.py` | Tonnetz key-transposition animation (Manim MP4) |
| `17_chord_transition_stats.py` | Bootstrap CIs and JSD significance |
| `18_chord_transition_temperature.py` | Temperature sweep over JSD |
| `19_chord_transition_quality.py` | Per-position NLL (exploratory) |
| `20_voice_leading_vs_temperature.py` | Per-progression voice leading vs T |
| `21_chord_melody_fit.py` | Task-grounded chord-melody fit |

The nine evaluation scripts are the **headline reproducibles**: a
reviewer can run any of them with the released checkpoints to
re-derive the headline numbers reported in the companion ISMIR
paper [@shen_chord_gpt_ismir]. Scripts 10–21 are the **paper-figure
reproducibles**: they produce every figure in that paper from the
JSON outputs of scripts 01–09 or directly from the checkpoints.
All 21 scripts are documented inline with usage instructions.

### Task-grounded evaluation

The default evaluation protocol for melody-to-chord systems
computes aggregate transition-distribution statistics over the
generated progressions. While useful, these statistics do not
condition on the input melody and can mask the user-facing quality
of the output (a progression that matches GT frequencies by
chance but ignores the melody is not useful).

To address this, `experiments/scripts/21_chord_melody_fit.py`
implements a task-grounded evaluation that, for every test
melody:

- Computes **chord-melody fit** (CMF): the proportion of melody
  notes that are chord tones of the model's generated chord at
  that frame.
- Computes **per-progression voice leading** (VL): the mean
  Tonnetz distance between consecutive chords in the *actually
  generated* progression.

These two metrics are reported at multiple sampling temperatures
so that downstream users can pick a default temperature matching
their preference for chord-melody fit vs progression smoothness.

### Headline numbers

The two checkpoints are trained with identical hyperparameters
and architecture, differing only in the chord encoding scheme.
Headline numbers (full analysis in the companion ISMIR paper
[@shen_chord_gpt_ismir]):

| Model | Best val loss | Teacher-forcing root ACC | Free-generation root ACC |
|:--|--:|--:|--:|
| Tonnetz (this paper) | **0.2610** | **0.9479** | **0.3303** |
| Absolute-pitch baseline | 0.3242 | 0.9379 | 0.0933 |
| Δ (Tonnetz − Absolute) | −0.0632 | +0.0100 | **+0.2371** |

The 23-fold amplification of the Tonnetz advantage between
teacher forcing and free generation is the central empirical
finding of the project.

### Reproducibility

- Determinism: training is deterministic with `--seed` argument;
  the released checkpoints were trained with `--seed 0`.
- Hardware: training completes in ~3 minutes on an NVIDIA A800
  GPU; on a CPU the same script runs in ~45 minutes for 8 000 steps.
- Software stack: Python ≥ 3.10, PyTorch ≥ 2.0, `musicpy ≥ 5.2`,
  `mido ≥ 1.3`. All dependencies are pinned in `requirements.txt`.
- Hardware for the analyses in the companion paper: all 21
  evaluation and visualisation scripts can be re-run on a single
  Apple-silicon laptop with PyTorch's MPS backend in under 30
  minutes total.

## Software Availability

- **Source code**:
  [`https://github.com/AMagicPear/Chord-GPT`](https://github.com/AMagicPear/Chord-GPT)
- **License**: MIT (see `LICENSE` in the repository root)
- **Archived release**: Zenodo DOI [TODO: add DOI after Zenodo
  upload of the v0.3.0 tagged release]
- **Programming language**: Python ≥ 3.10
- **Operating system**: cross-platform (tested on macOS 14 and
  Ubuntu 22.04)
- **Companion paper**: detailed experimental analysis is in the
  companion ISMIR 2027 paper [@shen_chord_gpt_ismir].

## AI Usage Disclosure

In line with the [JOSS AI Usage
Policy](https://joss.readthedocs.io/en/latest/policies.html#ai-usage-policy)
we disclose the following use of generative AI tools during the
development of Chord-GPT:

- **Tool use**: Large language models (ChatGPT / Claude) were
  used for *some* code refactoring suggestions, generating
  initial drafts of unit-test scaffolding, copy-editing the
  Markdown documentation, drafting prose in `paper-joss.md` and
  `paper-ismir.md`, and producing the visualisations (PNG / SVG /
  MP4 figures) and matplotlib analysis scripts in
  `experiments/scripts/10–21_*.py`. The model code in `src/model.py`,
  `src/tonnetz.py`, `src/key_detector.py`, and `src/chord_vocab.py`
  was authored by hand based on the music-theoretic design
  described in `docs/TONNETZ_DESIGN.md`.
- **Nature and scope**: AI assistance covered (a) writing the
  12 visualisation scripts (`experiments/scripts/10–21_*.py`),
  (b) drafting the figure captions and statistical analysis
  prose in the companion ISMIR paper, and (c) iterative
  editing of the video-script and B-station titles during the
  public-release preparation. All design decisions (Tonnetz
  coordinate choice, three-component linearisation, K-S profile
  selection, evaluation-metric selection, default sampling
  temperature) were made by the human author based on the
  music-theory literature and empirical experimentation.
- **Confirmation of review**: every AI-suggested change was
  reviewed, edited, and validated by the human author. All
  evaluative claims in the companion ISMIR paper (accuracy
  numbers, bootstrap CIs, JSD figures, chord-melody fit
  percentages, voice-leading distances) were verified against
  the actual experimental outputs by re-running the
  corresponding evaluation scripts.

## Acknowledgements

We thank the Hooktheory team for making their chord-melody
dataset publicly available, the creators of Karpathy's minGPT
for the reference Transformer implementation, and the musicpy
project for chord-interval utilities.

## References

<!--
Run: pandoc --cite --bibliography=paper.bib paper-joss.md -o paper-joss.pdf
Or hand-render the entries from paper.bib in the JOSS house style
(author-year-title-journal-DOI).
The empty list below is the placeholder — fill before submission.
-->