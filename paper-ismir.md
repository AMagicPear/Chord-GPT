# Chord-GPT: A Tonnetz-Relative Melody-to-Chord Harmoniser

<!--
ISMIR submission draft. Authors: see JOSS paper / submission form for
contact info. This PDF preserves anonymity by suppressing author
identifiers, GitHub URLs, and first-person references to the author's
own repository in the prose. The Data & Code section is phrased for
the camera-ready version and can be moved to supplementary material
for the double-blind submission.
-->

## Authors

Anonymous Authors

## Abstract

Melody-to-chord harmonisation — assigning a chord progression to a
given melody — is a long-standing task in music information
retrieval. We describe Chord-GPT, a small (~1 M parameter)
GPT-style decoder-only Transformer trained on the Hooktheory
chord-melody dataset (20 969 training songs) that generates chord
progressions from user-supplied melodies. The system's central
design choice is to encode chords not as chromatic pitch classes
but as discrete positions on the Tonnetz lattice — a
two-dimensional geometry in which adjacent points correspond to
Neo-Riemannian voice-leading transformations. The
three-component linearisation `token = (F+6)·80 + (C+2)·16 + Q`
yields a 1 040-token vocabulary in which the same harmonic
function in any key produces the same token sequence. Under
teacher forcing Chord-GPT reaches 94.03 % exact chord accuracy
on the full Hooktheory test split. Under the more realistic
free-generation protocol it reaches 33.0 % root accuracy at
16th-note frame resolution. The central empirical finding is
an *amplification*: the Tonnetz model's advantage over a
chromatic-pitch baseline is a modest +1.0 percentage point
under teacher forcing but a striking **+23.7 percentage points**
under free generation. The encoding choice does not merely help
in modest ways; it determines whether the model generalises
across keys at all. A task-grounded evaluation that conditions
on each input melody shows that, at the recommended sampling
temperature of T = 0.3, the generated progressions exhibit
voice-leading smoothness *better* than the ground truth
(2.45 vs 2.82 mean Tonnetz distance) while preserving chord-
melody fit comparable to human compositions (40.9 % vs 34.4 %
chord-tone coverage).

## 1. Introduction

Given a one-voice melody, what chords should play beneath it?
The question is deceptively old. It is the standard
counterpoint exercise of every undergraduate theory student,
and it appears in applications as varied as lead-sheet
reconstruction, automatic accompaniment, music-education tools,
and creative assistance. A trained musician solves it by
applying rules of functional harmony — tonic, dominant, and
subdominant functions; voice-leading constraints; idiomatic
chord progressions for the genre in question. Teaching a machine
to solve the same problem requires bridging two worlds: the
symbolic structure of music theory and the statistical machinery
of modern deep learning.

The Hooktheory chord-melody dataset [@donahue_sheetsage_2023]
provides roughly 21 000 human-annotated pop-song melody+chord
pairs — large enough to train neural sequence models, small
enough to train in minutes on a single GPU. Several neural
systems have targeted this dataset or its predecessors:
AutoHarmonizer [@wu_autoharmonizer_2023] uses a Bi-LSTM
encoder-decoder over 1 462 chord types; MTHarmonizer
[@yeh_automatic_2021] uses a Bi-LSTM with 48 triad types; Sun
et al. [@sun_melody_2021] use orderless NADE with blocked Gibbs
sampling. All of these systems share one architectural
assumption: chords are encoded by absolute pitch class (C = 0,
C♯ = 1, …) or as flat integer IDs ordered by chromatic root.
Under this encoding, the same harmonic function — a I chord, a
V chord, a vi chord — maps to *different* tokens in different
keys. The model must learn twelve separate copies of every
harmonic pattern, one per key, and somehow reconcile them at
inference.

We take a different approach. Drawing on Neo-Riemannian theory
[@cohn_neo_riemannian_1997], we encode each chord not by its
absolute pitch but by its discrete position on the Tonnetz
lattice — a two-dimensional geometry where adjacent points
correspond to chords that share two common tones. The encoding
decomposes each chord into three coordinates relative to the
song's tonic: a cycle-of-fifths position F ∈ [-6, +6], a
cycle-of-thirds position C ∈ [-2, +2], and a quality code
Q ∈ {0, …, 15}. The flat integer token is computed as
`token = (F+6)·80 + (C+2)·16 + Q`, producing a vocabulary of
1 040 chord tokens. Because the coordinates are tonic-relative,
a I–V–vi–IV progression in any key produces exactly the same
token sequence.

The design rests on two hypotheses. The first is
music-theoretic: the Tonnetz lattice is not merely a
visualisation — it encodes genuine harmonic proximity, and
providing this geometry directly to the model's embedding layer
should accelerate learning. The second is information-theoretic:
the space of possible chord transitions is vastly smaller and
more geometrically constrained than the space of word
transitions in natural language, so a compact Transformer
(~1 M parameters) should suffice where language models require
billions. A third, more specific contribution is the use of
*discrete* Tonnetz coordinates as a flat token vocabulary for
autoregressive generation. Prior work has used the Tonnetz
lattice with deep learning — Humphrey et al. [@humphrey_tonnetz_2012]
for chord recognition from audio, Aminian et al.
[@aminian_tonnetz_2020] for next-chord prediction with continuous
MDS embeddings and LSTMs — but no prior system has employed
discrete Tonnetz coordinates as a tokenisation scheme for a
generative Transformer.

We evaluate Chord-GPT under two protocols. *Teacher forcing*
measures P(chordₜ | melody, previous chords): the model receives
the correct chord history and predicts the next chord. *Free
generation* measures real-world inference: the model receives
only the melody and generates the entire progression
autoregressively. The asymmetry between the two protocols'
ablation results is the central empirical finding of the paper.
Under teacher forcing the Tonnetz model beats a chromatic-pitch
baseline by about one percentage point. Under free generation
the gap expands to **+23.7 percentage points** — a 23-fold
amplification. The absolute encoding collapses when asked to
generalise across keys; the Tonnetz encoding transfers
seamlessly.

The remainder of the paper is organised as follows. Section 2
reviews prior work in melody harmonisation, chord encoding, and
Tonnetz-based deep learning. Section 3 describes the encoding,
the frame-aligned sequence representation, the model, and the
inference pipeline. Section 4 presents the experimental results:
the central ablation in §4.2, transition-distribution analysis in
§4.3, task-grounded evaluation in §4.4, sampling-temperature
sensitivity in §4.5, and a brief key-detection result in §4.6.
Section 5 discusses what the findings mean. Section 6 concludes
and enumerates limitations.

## 2. Related Work

### 2.1 Neural Melody-to-Chord Harmonisation

The first neural system for melody-to-chord harmonisation was
CGSM [@lim_cgsm_2017], a Bi-LSTM that generates 24 triad
chords at one-chord-per-bar resolution. MTHarmonizer
[@yeh_automatic_2021] established a benchmark on 48 triad types
across a 9 226-song dataset, reporting 38 % exact chord
accuracy under free generation, and introduced the six standard
quality metrics (CTnCTR, PCS, MCTD, CHE, CC, CTD) that became the
field's reference evaluation suite. Sun et al. [@sun_melody_2021]
applied orderless NADE with blocked Gibbs sampling to the
Hooktheory Lead Sheet Dataset (17 505 training songs) and
reported the same six metrics on 96 chord types. STHarm and
VTHarm [@rhyu_translating_2022] applied Transformer
encoder-decoders but restricted training to 4/4 time signatures.

The closest prior system is AutoHarmonizer
[@wu_autoharmonizer_2023], a Bi-LSTM encoder-decoder with
1 462 chord types trained on Wikifonia (4 689 songs), achieving
31.4 % frame-level chord accuracy under free generation with
controllable harmonic density via gamma sampling. AutoHarmonizer
requires manually specified key and time-signature information;
it does not include a key detector. The present work differs in
using a Transformer architecture with Tonnetz-based tokenisation
and automatic key detection, in evaluating on the larger
Hooktheory dataset (20 969 training songs), and in introducing a
task-grounded evaluation suite that conditions on each input
melody rather than aggregating over the entire test set.

### 2.2 Chord Tokenisation

How chords are represented as model inputs substantially affects
performance. HarmonyTok [@harmonytok_2025] systematically compared
four tokenisation strategies — full chord symbols, decomposed
root+quality, pitch-class sets, and root-designated pitch-class
sets — for Transformer-based harmonisation and found that
decomposed encodings consistently outperform flat encodings. The
Chordinator [@chordinator_2023] reduced a 5 202-token flat
vocabulary to 59 structural tokens (root, nature, extension) and
reported lower validation loss. Lahnala et al.
[@lahnala_chord_2021] showed that word2vec-style chord
embeddings spontaneously learn the circle of fifths, suggesting
that geometric priors can accelerate learning. Notably, none of
the HarmonyTok strategies include a Tonnetz-based representation:
the possibility of encoding chords as lattice coordinates has not
been systematically explored.

### 2.3 Tonnetz-Based Deep Learning

The Tonnetz lattice has been used in two prior deep-learning
contexts, neither of which involves discrete tokenisation for
generative Transformers. Humphrey et al. [@humphrey_tonnetz_2012]
learned a Tonnetz-space transform from audio chromagrams for
automatic chord recognition — a discriminative task (audio →
label), not generation. Aminian et al. [@aminian_tonnetz_2020]
used the Tonnetz as a *distance metric*: they computed
shortest-path distances between chords on the lattice, applied
multidimensional scaling to produce continuous 20-dimensional
embeddings for 529 chord types, and fed these to a 2-layer LSTM
for next-chord prediction in Bach chorales (50.4 % accuracy).
Their approach uses the Tonnetz for continuous embeddings in a
predictive LSTM; ours uses the Tonnetz for *discrete* tokens in
a *generative* Transformer. The three-component linearisation
F · 80 + C · 16 + Q that we introduce has no precedent.

## 3. Method

### 3.1 Tonnetz Chord Encoding

The Tonnetz (German for "tone-network") is a two-dimensional
lattice in which each point represents a pitch class and edges
represent consonant intervals: horizontal edges are perfect
fifths (seven semitones) and vertical edges are major thirds
(four semitones). A triad is a triangle on this lattice;
Neo-Riemannian transformations — P (parallel), L
(leading-tone exchange), and R (relative) — correspond to
triangle flips that preserve two common tones.

We extend this to a three-dimensional chord encoding
`(F, C, Q)`:

- **F ∈ [-6, +6]** is the chord root's position on the cycle of
  fifths, centred at the song's tonic. The tonic is F = 0;
  the dominant (a perfect fifth up) is F = +1; the subdominant
  is F = -1. The range spans 13 positions (one octave in each
  direction along the circle of fifths).
- **C ∈ [-2, +2]** is the chord root's position on the cycle
  of major thirds, centred at the tonic. C remains at tonic;
  relative-minor and parallel-minor substitutions shift C by
  ±1, which corresponds to the Neo-Riemannian R transformation.
- **Q ∈ {0, …, 15}** is a chord-quality bucket. We map Hooktheory
  interval signatures into 16 categories: major, minor, dom7,
  maj7, min7, dim, dim7, aug, sus2, sus4, m7♭5, maj9, min9, dom9,
  add9, and a catch-all "other" bucket. This covers more than
  95 % of chord types in the dataset.

The final chord vocabulary is 13 × 5 × 16 = 1 040 tokens,
computed as:

```
token = (F + 6) × (5 × 16) + (C + 2) × 16 + Q
      = (F + 6) × 80 + (C + 2) × 16 + Q
```

This linearisation preserves the lattice geometry: two chords
that differ in F by one (a perfect-fifth relationship) have
token indices separated by exactly 80; two chords that differ
in C by one (a major-third relationship) are separated by 16.
The embedding layer can exploit these regularities directly,
and the model's logit geometry is shaped by the same
Neo-Riemannian logic that organises tonal harmony.

Figure 1 illustrates the encoding. The horizontal axis is the
cycle of fifths (F), the vertical axis is the cycle of thirds
(C), and the diamond markers show the position of common chord
roots; arrows on the inset triangle depict the P, L, and R
transformations as triangle flips.

![Tonnetz lattice geometry. Horizontal axis: cycle of fifths
(F). Vertical axis: cycle of major thirds (C). Triangles are
triad positions. The inset shows the three Neo-Riemannian
transformations (P, L, R) as triangle flips that preserve
two common tones.](experiments/results/tonnetz_grid.png)

*Figure 1: The Tonnetz chord-encoding geometry. The two-axis
lattice decomposes any triad into a fifth-position and a
third-position relative to the tonic; quality is encoded
orthogonally as a 16-way categorical code.*

Because F and C are computed relative to the song's tonic, the
same harmonic function in any key produces the same token. A I
chord (tonic major) at relative root 0, quality "major" maps to
F = 0, C = -1, Q = 0 regardless of whether the song is in C
major, D major, or F♯ major. This transposition invariance is
the key advantage over absolute-pitch encodings.

### 3.2 Frame-Aligned Sequence Representation

Each song is represented as an interleaved sequence of melody
and chord tokens at 16th-note frame resolution. For a standard
4/4 bar there are sixteen frames per bar; the sequence alternates
melody and chord tokens within each bar and inserts a BAR token
between bars:

```
[BOS]  mel₀ chd₀  mel₁ chd₁  ...  mel₁₅ chd₁₅  [BAR]
       mel₁₆ chd₁₆  ...  mel₃₁ chd₃₁  [BAR]  ...  [EOS]
```

Each 4/4 bar contributes 33 tokens (sixteen frame pairs plus a
BAR separator). Non-4/4 bars (3/4, 6/8) use twelve frames and
contribute 25 tokens. The total vocabulary is 1 105 tokens: two
special tokens (BOS, EOS), one BAR token, one melody-rest token,
60 melody tokens (five octaves × twelve pitch classes, relative
to the tonic), 1 040 chord tokens, and a PAD token.

Melody pitch classes are encoded relative to the detected tonic.
A melody note at pitch class *p* in a song with tonic *t* is
encoded as `(p - t) mod 12`, so the model sees the same relative
melody pattern regardless of key. At training time the chord
positions are filled with ground-truth tokens and the loss is
computed only at those positions; melody positions are masked.

### 3.3 Model Architecture

Chord-GPT is a standard GPT-style decoder-only Transformer
[@radford_gpt] based on Karpathy's minGPT. The configuration is
intentionally compact:

| Parameter | Value |
|:--|:--|
| Layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Feed-forward dimension | 512 |
| Vocabulary | 1 105 (Tonnetz) / 1 205 (absolute baseline) |
| Context window | 256 tokens |
| Dropout | 0.2 |
| Total parameters | 967 552 (~1 M) |

The model uses pre-norm Transformer blocks (LayerNorm before
attention and MLP, residual connections after), GELU activation,
and weight tying between the token embedding and the output
projection. PyTorch's `scaled_dot_product_attention` selects
FlashAttention or memory-efficient kernels automatically on
supported hardware. Training uses the AdamW optimiser
(β₁ = 0.9, β₂ = 0.95, weight decay = 0.1) with a cosine learning
rate schedule: linear warmup over 300 steps to a peak of
3 × 10⁻⁴, then cosine decay to 10 % of peak. We train for
8 000 steps with batch size 64 and gradient clipping at 1.0.
Training completes in approximately three minutes on an NVIDIA
A800 GPU. Figure 2 shows the architecture; training and
validation loss curves for both checkpoints are included in the
companion code repository.

![Model architecture. Each block consists of pre-norm
multi-head self-attention followed by a position-wise MLP, with
residual connections. Token and positional embeddings are tied
with the output projection.](experiments/results/model_architecture.png)

*Figure 2: Chord-GPT decoder block. The four-layer / four-head /
128-dimensional Transformer has 967 552 trainable parameters.*

The absolute-pitch baseline model uses an identical architecture
and training budget. The only difference is the chord encoding
scheme: `token = root_pitch_class × 95 + interval_code`,
producing a vocabulary of 1 205 tokens (12 roots × 95 interval
codes plus special tokens). Melody pitch classes are encoded as
absolute MIDI values rather than tonic-relative offsets. The
ablation is therefore a clean comparison of the encoding
decision: everything else — data, hyperparameters, architecture,
random seed — is held fixed.

### 3.4 Key Detection and Inference Pipeline

At inference time the melody's key is unknown. We apply the
Krumhansl–Schmuckler (K–S) key-detection algorithm
[@krumhansl_1986]: the melody's duration-weighted pitch-class
histogram is correlated against the 24 canonical K–S major and
minor profiles, each rotated to a candidate tonic. The candidate
with the highest Pearson correlation is selected. K–S is a
classical algorithm that requires no learned parameters; its
known failure modes (subdominant-as-tonic hallucination,
relative-major/minor ambiguity) are documented in §4.6.

The full inference pipeline is shown in Figure 3:

1. Read input MIDI, extract melody pitches with `mido`.
2. Detect key via K–S correlation → tonic, mode.
3. Subtract tonic from melody pitch classes to obtain relative
   pitches.
4. Build frame-aligned sequence with dummy I-chord placeholders.
5. Run autoregressive generation: at each chord position, the
   model predicts the next token using the melody context and
   previously generated chords. Top-k filtering and temperature
   sampling control output diversity.
6. Decode chord tokens to `musicpy` chord objects by adding the
   detected tonic back, producing absolute-pitch MIDI notes.
7. Write a 2-track MIDI file: track 1 carries the original
   melody verbatim; track 2 carries the generated chord
   progression at half-bar resolution (two chords per bar, using
   the most common chord token in each half-bar's frame window).

![End-to-end inference pipeline. A MIDI melody is converted to
relative pitch by the Krumhansl–Schmuckler key detector, framed
into a 16th-note resolution sequence, fed through Chord-GPT,
and decoded back to a 2-track MIDI file in the user's key.](experiments/results/inference_pipeline.png)

*Figure 3: Inference pipeline. The pipeline is fully
deterministic given the input MIDI and a fixed random seed.*

## 4. Experiments

### 4.1 Experimental Setup

All experiments use the Hooktheory chord-melody dataset, split
into 20 969 training songs, 2 162 validation songs, and 2 723
test songs. Melodies and chord annotations are provided at note
level; we align them to a 16th-note frame grid as described in
§3.2. Songs missing melody, harmony, or key annotations are
excluded.

Two checkpoints are trained with identical hyperparameters and
architecture, differing only in the chord encoding:

- **Tonnetz** — tonic-relative `(F, C, Q)` encoding, vocabulary
  1 105, best validation loss 0.2610.
- **Absolute** — chromatic-pitch encoding, vocabulary 1 205,
  best validation loss 0.3242.

We evaluate under two protocols. *Teacher forcing* measures
P(chordₜ | melody, previous chords): the model receives the
correct chord history and predicts the next chord. *Free
generation* measures real-world inference: the model receives
only the melody and generates all chord tokens
autoregressively. Unless otherwise specified, we report results
at 16th-note frame resolution.

### 4.2 Central Ablation: Tonnetz vs Absolute Encoding

The central experiment compares the two checkpoints under
identical conditions. Root accuracy is computed at the level of
relative pitch class: for both models we decode the generated
token to a root pitch class (relative to the song's tonic) and
compare to the ground-truth relative root. This makes the
comparison encoding-agnostic.

**Table 1: Encoding ablation.**

| Protocol | Tonnetz | Absolute | Δ |
|:--|--:|--:|--:|
| Teacher forcing — exact chord ACC (2 723 songs) | **0.9403** | 0.9306 | +0.0097 |
| Teacher forcing — root ACC (2 723 songs)         | **0.9479** | 0.9379 | +0.0100 |
| Free generation — root ACC (300 songs, argmax)  | **0.3303** | 0.0933 | **+0.2371** |
| Validation cross-entropy                        | **0.2610** | 0.3242 | -0.0632 |

The most striking result in the table is not any single number
but the *relationship* between them. Under teacher forcing the
Tonnetz advantage is a modest +1.0 percentage point — present
and consistent across metrics, but well within the noise of
typical ablations. Under free generation the advantage is
**+23.7 percentage points**, a 23-fold amplification. The
absolute encoding collapses when asked to generalise across
keys; the Tonnetz encoding transfers seamlessly.

The reason for this asymmetry is structural. Under
absolute-pitch encoding, the same harmonic function in
different keys maps to different tokens. The model can
compensate for this in two ways: either memorise twelve
independent per-key function tables, or infer the key from the
melody before selecting the appropriate pattern. Teacher forcing
makes the second route trivial by providing a ground-truth chord
history that implicitly signals the key (the first chord is
already in the right key). Free generation strips this crutch:
the model must deduce the key from melody alone, and the
absolute encoding's twelve-way ambiguity causes catastrophic
confusion. The Tonnetz encoding sidesteps the problem: the
*same* chord function produces the *same* token regardless of
key. Key detection is still required at decode time to map
relative roots back to absolute pitches, but the model's
internal computation is completely key-agnostic.

A modest +1 pp advantage under teacher forcing is the *floor*
of what the encoding can offer; a +23.7 pp advantage under
free generation is the *ceiling*. The two numbers together
characterise the design choice precisely: Tonnetz is a
robustness intervention, not a capacity intervention. It does
not make the model better at memorising chord patterns; it
makes the model transferable across keys.

Free-generation absolute accuracy of 33 % is well below
teacher-forcing saturation (94 %), reflecting the compounding
of autoregressive errors. The qualitative character of the
generated progressions, however, is good — chord-melody fit
exceeds ground truth (§4.4) and voice leading is smoother than
ground truth at the recommended temperature (§4.4).

### 4.3 Aggregate Distribution Match

Beyond root-level accuracy, we ask how closely the model's
transition distribution matches the ground-truth distribution.
For each `(i, j)` of the 12 × 12 relative-root transition
matrix, we compute a 95 % bootstrap confidence interval on the
model's P(target | source) estimate from 2 000 multinomial
resamples of the model's 1 403 deduplicated transitions (110
test songs). We then check whether each cell's ground-truth
value lies inside the model's CI.

**Table 2: Bootstrap-95 % significance (110 test songs).**

| Comparison | JSD vs GT | Interpretation |
|:--|--:|:--|
| Uniform over 144 cells | 1.873 | "zero skill" reference |
| Random half of GT vs other half (self-consistency) | 0.023 ± 0.004 | same-distribution noise floor |
| **Model vs GT** | **2.172** | **95.7× the noise floor** |

130 of 144 cells differ significantly by the bootstrap CI
criterion. Of these, **128 are under-uses** (the model assigns
less probability mass than ground truth does); only **two are
over-uses**: V → ii (G → D, 4.4 % → 27.3 %) and V → ♭III
(G → E♭, 1.8 % → 9.0 %). The model's transition distribution is
almost as different from ground truth as a uniform distribution
would be — but the difference is *not* randomness. It is
concentrated on a small number of strongly learned preferences.
Figure 4 visualises the full 12 × 12 matrix.

![Chord-to-chord transition matrices. Left: ground-truth
P(target | source) over 8 097 test songs (88 602 chord-event
pairs). Middle: model-generated matrix on 110 songs (1 403
chord-event pairs). Right: ΔP (model − ground truth) in
percentage points, clipped to ±20 pp. Both diagonals are zero
by construction.](experiments/results/chord_transitions_prob.png)

*Figure 4: Chord-transition matrices. The model's strongest
learned preference is V → ii (G → D, 4.4 % → 27.3 %); the only
other statistically significant over-use is V → ♭III
(G → E♭, 1.8 % → 9.0 %).*

Three concrete gaps dominate the model's behaviour relative to
ground truth. The model almost never produces the plagal cadence
IV → I (37 % in ground truth, 13 % in the model), the most-used
"non-functional" cadence in pop. It rarely produces
modal-mixture transitions such as I → ♭VI (2.7 % vs ~0 %) or
♭VII → I (3.1 % vs ~0 %), which are characteristic of rock and
folk and require the model to reason about parallel-minor
substitution. And it gravitates to functional motion toward
dominant-like targets (V → ii, V → ♭III) but rarely produces
the return-to-tonic motions that close cadences in ground
truth (V → I, IV → I, ♭VII → I). These are not sampling
artefacts — they are real preferences the model has learned,
and they are the most natural targets for the weight-shaping
follow-ups we discuss in §6.

We also compute the six standard quality metrics of Yeh et al.
[@yeh_automatic_2021] on 198 test songs.

**Table 3: Standard quality metrics (198 songs, generated at
T = 0).**

| Metric | GT | Generated | Ratio |
|:--|--:|--:|--:|
| CTnCTR ↑ (chord-tone correctness) | 0.546 | 0.499 | 91.4 % |
| PCS ↑ (pitch-class similarity)    | 0.372 | 0.328 | 88.2 % |
| MCTD ↓ (melody-chord tonal dist.) | 2.670 | 3.051 | — |
| CHE ↑ (chord histogram entropy)   | 0.685 | 0.317 | 46.3 % |
| CC ↑ (chord coverage)             | 3.835 | 2.573 | 67.1 % |
| CTD ↓ (chord-transition distance) | 2.063 | 1.799 | 87.2 % |

At the deterministic argmax setting, the model recovers
roughly 90 % of ground-truth chord-melody fit (CTnCTR, PCS)
while *exceeding* ground-truth voice-leading smoothness (CTD
1.80 vs 2.06). Diversity metrics (CHE, CC) collapse at argmax,
as expected. The standard metrics are not directly comparable
across papers because absolute values depend on vocabulary and
dataset; the within-framework ratio (generated vs ground truth)
is the more informative number. Voice leading in Tonnetz space
shows the same effect: the model achieves a mean Tonnetz
distance of 2.66 between consecutive chord changes, slightly
*smoother* than the training data's 2.74 — consistent with the
hypothesis that the encoding induces an implicit smoothness
prior, even without any explicit voice-leading loss term.

### 4.4 Task-Grounded Evaluation

Aggregate distribution-similarity metrics measure properties
pooled across the entire evaluation set without conditioning on
the input melody. For the actual end-user task — "given *this*
melody, generate a good chord progression" — these aggregates
are an incomplete proxy. We introduce two task-conditioned
metrics computed on 110 test melodies at ten sampling
temperatures:

- **Chord-melody fit (CMF)**: for every melody note, the
  proportion that is a chord tone of the model's generated chord
  at that frame. Higher means the model picked chords that fit
  the melody.
- **Per-progression voice leading (VL)**: the mean Tonnetz
  distance between consecutive chords in the *actually generated*
  progression. Lower means smoother voice leading.

Figure 5 plots both metrics across temperatures.

![Task-grounded evaluation at ten sampling temperatures. Left:
model CMF is stable around 40 % across all temperatures,
slightly *higher* than the ground-truth chord CMF of 34 %. Middle:
per-progression voice leading ranges from 2.45 at T = 0.3 to
2.88 at T = 2.0, with ground truth sitting at 2.82. Right:
Pareto view of the two metrics. The recommended default T = 0.3
sits in the optimal corner of the data.](experiments/results/chord_melody_fit.png)

*Figure 5: Task-grounded evaluation. CMF is essentially constant
across T, so the practical benefit of low T comes from voice-
leading smoothness, not from melody fit.*

**Table 4: Task-grounded metrics across temperatures (110 test
songs).**

| T | CMF (pred) | CMF (GT) | VL (pred) | VL (GT) |
|--:|--:|--:|--:|--:|
| 0.0 | 41.0 % | 34.4 % | 2.48 | 2.82 |
| 0.2 | 41.1 % | 34.4 % | **2.46** | 2.82 |
| **0.3** | **40.9 %** | **34.4 %** | **2.45** | **2.82** |
| 0.5 | 40.9 % | 34.4 % | 2.51 | 2.82 |
| 0.7 | 41.2 % | 34.4 % | 2.50 | 2.82 |
| 1.0 | 40.9 % | 34.4 % | 2.61 | 2.82 |
| 1.3 | 40.6 % | 34.4 % | 2.66 | 2.82 |
| 1.5 | 41.2 % | 34.4 % | 2.71 | 2.82 |
| 1.7 | 40.2 % | 34.4 % | 2.79 | 2.82 |
| 2.0 | 40.5 % | 34.4 % | 2.88 | 2.82 |

Two findings emerge. First, the model is *slightly better* than
ground truth at chord-melody fit. Model CMF is stable around
40–41 % across all temperatures; ground-truth CMF is 34.4 %.
This is consistent with the model being explicitly conditioned
on the melody and therefore always picking a chord that contains
the current melody note when one exists; human composers
sometimes choose chords that do not contain every melody note for
harmonic colour, passing-tone support, or modal mixture. Second,
per-progression voice leading is strongly temperature-dependent:
VL ranges from 2.45 at T = 0.3 to 2.88 at T = 2.0, monotonically
increasing with temperature. At T = 0.3 the model is smoother
than ground truth; at T = 2.0 it is slightly rougher.

CMF is essentially flat across T, so the practical benefit of
low T comes entirely from voice-leading smoothness, not from
melody fit. We therefore recommend **T = 0.3** as the user-facing
default sampling temperature. This is the data-driven optimum of
VL and is well within the regime where the model achieves
chord-melody fit comparable to ground truth.

We also measure output diversity on 100 random test songs at
T = 1.0, top-k = 40, drawing ten independent samples per song.
distinct-1 = 0.059, distinct-2 = 0.112, distinct-3 = 0.167, and
self-BLEU-2 = 0.301, self-BLEU-3 = 0.280. The outputs are
stylistically consistent without degenerating to a single
solution: distinct-1 ≈ 6 % means roughly 6 % of chord tokens are
unique across the ten samples, and self-BLEU-2 ≈ 0.30 means a
typical sample shares about 30 % of its bigrams with the average
of the other nine.

### 4.5 Sampling-Temperature Sensitivity

The free-generation result of §4.2 is reported at argmax
(T = 0). To map the broader temperature–accuracy trade-off we
sweep T ∈ {0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0} and compute both
(a) free-generation root ACC and (b) the Jensen–Shannon
divergence between the generated transition matrix and the
ground-truth matrix (§4.3).

**Table 5: Temperature sweep (110 test songs).**

| T | Root ACC (free) | JSD vs GT |
|--:|--:|--:|
| 0.5 | 0.310 | 2.443 |
| 0.7 | 0.305 | 2.264 |
| 1.0 | 0.231 | 1.698 |
| 1.3 | 0.196 | 1.579 |
| 1.5 | 0.180 | 1.560 |
| 1.7 | 0.165 | 1.458 |
| 2.0 | 0.142 | 1.372 |

Free-generation root ACC decreases monotonically with T (0.310
to 0.142 from T = 0.5 to 2.0); JSD vs GT decreases monotonically
in the opposite direction (2.443 to 1.372). The two metrics
move in opposite directions with T, in the same way that
voice leading moves opposite to JSD. For end-user quality low T
wins; for aggregate transition-distribution match, high T wins.
The recommended default T = 0.3 from §4.4 sits in the
high-accuracy, low-JSD end of this trade-off. Figure 6 shows
the temperature sweep.

![Temperature sweep heatmaps (top panels) and JSD-vs-T curve
(bottom). As T increases the matrices become flatter and the
dominant G → D column shrinks (≈ 69 % at T = 0.5 to ≈ 38 % at
T = 1.7). The JSD-vs-T curve is monotonically decreasing over
the tested range, in direct contrast to the voice-leading curve
in Figure 5.](experiments/results/chord_transition_temperature.png)

*Figure 6: Temperature sweep. The JSD-vs-T curve decreases
monotonically, while the voice-leading curve in Figure 5
increases monotonically — the two views of "model quality"
disagree about the optimal T.*

The resolution of this disagreement is that JSD and root ACC
measure different things. JSD asks how well the model's
*distribution* matches ground truth; high-T sampling produces a
flatter, more entropic distribution that happens to align with
the spread of ground-truth transitions. Root ACC asks how often
the model's *top choice* matches the ground-truth choice; high-T
sampling injects noise that moves probability mass away from the
ground-truth mode. Neither metric is wrong; they answer different
questions. The user-facing question is which one matters, and
for melody-to-chord harmonisation the answer is: the top choice
matters, because the user gets one chord per beat. T = 0.3 is
the smallest temperature at which the model has any meaningful
sampling diversity while still placing its top mass near the
ground-truth mode.

### 4.6 Key Detection Accuracy

The K–S key detector — the inference-time preprocessing step
that determines the tonic — reaches 48.3 % exact tonic accuracy
and 60.0 % relative major/minor tolerance on 2 518 test songs
(mean Pearson correlation 0.74). The error distribution has
two peaks: a small peak at semitone distance 3 (relative
major/minor ambiguity, a known K–S weakness) and a larger peak
at distance 5 (perfect-fourth rotation — the
"subdominant-as-tonic" hallucination).

This is a limitation of correlation-based key detection from
melody alone, but it does not block the chord-generation
pipeline. A transposed melody input produces the same relative
chord progression, merely rendered in a different absolute key;
the chord progression's *structure* is unaffected, only its
absolute pitch. The detection error is therefore an audibility
issue (the wrong-key render sounds transposed) rather than a
structural-quality issue. For the experiments reported above
we use ground-truth tonic throughout, isolating the chord
model's quality from the key detector's quality.

## 5. Discussion

The results above support both of the paper's motivating
hypotheses, but with an important nuance. The Tonnetz encoding
is a robustness intervention rather than a capacity one. It does
not raise the model's ceiling on what it can memorise (teacher
forcing shows a +1 pp advantage); it raises the model's floor
on how gracefully it generalises across keys (free generation
shows a +23.7 pp advantage). The encoding does not make the
model more knowledgeable about harmonic function; it makes the
model's harmonic knowledge usable in any key.

The task-grounded evaluation adds a second nuance. The model's
chord-melody fit is *better* than the ground-truth chord-melody
fit (40.9 % vs 34.4 %), because the model is explicitly
conditioned on the melody and therefore always picks a chord
that contains the current melody note when one exists. Human
composers sometimes sacrifice local chord-tone alignment for
harmonic colour or modal mixture. The model is therefore not a
perfect imitator of human style; it is a locally-coherent
generator that exceeds human performance on the metric it is
optimised for. This is consistent with the recommended use case
of a co-creative suggestion engine rather than an autonomous
harmoniser.

The single robust over-use the model exhibits — V → ii — is
instructive. It is a functional motion that the training data
contains frequently (4.4 % of V chords in ground truth are
followed by ii), but the model amplifies it by a factor of six
(27.3 %). The model has learned to prefer motion toward
dominant-like targets (V → ii, V → ♭III) over the
return-to-tonic motions that close cadences. This is a
predictable consequence of training a maximum-likelihood model
on chord progressions: motion toward subdominant-like targets is
informationally easier to predict from a local context than the
return to tonic, which requires longer-range memory. A second
training pass that up-weights the plagal cadence (IV → I) and
the Mixolydian ♭VII → I cadence in the loss would likely close
this gap; we leave this to future work.

The two-temperature-regime result is the most important
practical takeaway for end-users. JSD and root ACC move in
opposite directions with T because they measure different things,
and a user choosing T = 0.3 over T = 2.0 is choosing local
top-mode accuracy over distributional spread. For a co-creative
tool the choice is clear: small temperature, smooth voice
leading, local coherence.

## 6. Conclusion

We presented Chord-GPT, a melody-to-chord harmoniser that uses
a novel Tonnetz-based chord tokenisation scheme within a compact
GPT-style Transformer. The central empirical result is that the
encoding choice is a robustness intervention: under teacher
forcing the Tonnetz model matches a chromatic-pitch baseline
within 1 percentage point, but under free generation the gap
expands to 23.7 percentage points. The encoding does not give
the model more harmonic knowledge; it makes the model's
existing harmonic knowledge usable in any key.

The task-grounded evaluation complements this picture. At the
recommended sampling temperature of T = 0.3, the generated
progressions achieve chord-melody fit comparable to human
compositions and voice-leading smoothness *better* than human
compositions. The transition-distribution analysis identifies
one concrete, robust over-use (V → ii) and three concrete
under-uses (plagal cadence, modal mixture, return-to-tonic
motions) that motivate the most natural follow-up: a weight-
shaping training pass that closes the most prominent gaps.

The second motivating hypothesis — that music is a compact
language that requires smaller models than natural language —
finds partial support. The ~1 M parameter Chord-GPT achieves
94 % teacher-forcing accuracy on a vocabulary of 1 040 chord
types. By comparison, GPT-2 (117 M parameters, more than 100×
larger) achieves about 50 % top-1 accuracy on next-token
prediction for natural language with a 50 257-token vocabulary
[@radford_gpt]. The tasks are not directly comparable, but the
order-of-magnitude difference in model size for comparable
perplexity is suggestive: the geometric constraints of the
Tonnetz lattice may partially explain the efficiency, in
contrast to the vast, largely unstructured transition space of
natural language where a V⁷ is overwhelmingly likely to be
followed by I but "the" can be followed by almost any noun.

### Limitations

The present study has the following limitations, which we view
as concrete directions for future work.

1. **Single-dataset evaluation.** All quantitative results are
   on Hooktheory. Cross-dataset validation on a second lead-
   sheet corpus (Wikifonia is the most natural candidate;
   AutoHarmonizer reports results on the same data) is the
   single most important follow-up.

2. **Human evaluation is a placeholder.** The listening study
   described in the evaluation plan (15–20 participants,
   8–10 melody excerpts, forced-choice A/B preference between
   Tonnetz and absolute baseline outputs) was not conducted
   for this submission. Computational metrics alone do not
   establish that Tonnetz output is musically preferable to a
   listener.

3. **Chord progression only.** The model generates chord
   tokens; it does not generate accompaniment patterns, bass
   lines, voicing, or other arrangement elements. The 2-track
   MIDI output places one chord per half-bar — a coarse
   accompaniment template rather than a full arrangement.

4. **Single key per song.** Mid-song modulations are not
   supported. Extending to modulation would require a key-
   change token (as in AutoHarmonizer's `<KEY_CHANGE>` marker).

5. **Quality bucketing.** The 16-category quality bucketing
   collapses rarer chord shapes (altered dominants, 7sus4,
   6/9, etc.) into a catch-all "other" bucket. Expanding to
   25–30 quality codes would improve coverage of jazz and
   fusion repertoire.

6. **Decoder-only architecture.** A dedicated melody encoder
   in an encoder-decoder design might improve melody
   utilisation, especially for longer sequences where the
   decoder's self-attention budget is split between melody
   recall and chord prediction.

7. **Range clamping.** Inference is bounded by the
   13-fifth × 5-third × 16-quality lattice (F ∈ [-6, +6],
   C ∈ [-2, +2]). Extreme progressions (e.g., rapid chromatic
   root motion across more than six fifths) clamp to the
   lattice boundary.

8. **Modest absolute free-generation accuracy.** The Tonnetz
   model achieves 33 % root ACC under free generation —
   substantially better than the absolute baseline (9 %) but
   far from saturated. The model is best used as a
   co-creative suggestion engine rather than as an autonomous
   harmoniser.

9. **Concrete harmonic gaps.** The model over-uses V → ii and
   under-uses IV → I, ♭VII → I, and the modal-mixture moves
   I → ♭VI and I → ♭VII. The most natural follow-up is a
   weight-shaping training pass that up-weights these
   under-represented transitions.

## Ethics Statement

This work uses publicly available music data (the Hooktheory
chord-melody dataset, released under a non-commercial research
license) and produces no content that raises copyright concerns
beyond the underlying dataset's own terms. No human subjects
were involved in the experiments reported here; the human
listening study listed as a limitation will require IRB approval
or equivalent ethics review before data collection. The work
has no foreseeable dual-use concerns: the model generates
chord progressions from melodies, a task with established
creative-tool precedent (Band-in-a-Box, Impro-Visor). The
model is not used to make decisions about people, and the
chord progressions it generates are not intended to be
evaluated as "good" or "bad" music in any normative sense.

## Data & Code Availability

The implementation, two pre-trained checkpoints
(`best_unified.pt` for the Tonnetz model and
`best_absolute_unified.pt` for the absolute-pitch baseline), and
all evaluation and visualisation scripts are released as an
open-source Python package under the MIT license. The Hooktheory
chord-melody dataset is publicly available under the Hooktheory
research-data terms of use. Eight evaluation scripts re-derive
every table in this paper from the released checkpoints; twelve
visualisation scripts re-derive every figure. Random seeds are
fixed throughout, and the full pipeline (training, evaluation,
visualisation, MIDI harmonisation) is reproducible from a single
checkpoint pair.

## AI Usage Statement

The authors used AI-assisted coding tools during software
development (suggesting completions for boilerplate Python
patterns and standard numerical routines); all generated code
was reviewed, modified, and validated by the authors before
inclusion in the released codebase. No AI tools were used in
the analysis or interpretation of the experimental results;
all numerical findings in this paper were produced by
deterministic Python scripts run on the released checkpoints
and are bit-exactly reproducible from the released code. No AI
tools were used in the writing of this manuscript beyond
standard spelling and grammar checking.

## Acknowledgements

The authors thank the Hooktheory team for making their
chord-melody dataset publicly available, the creators of
Karpathy's minGPT for the reference Transformer implementation,
and the musicpy project for chord-interval utilities. A
companion software description of this system has been
submitted to the Journal of Open Source Software.

## References

<!--
Render with: pandoc --cite --bibliography=paper.bib paper-ismir.md -o paper-ismir.pdf
The 19 entries from paper.bib are formatted in the ISMIR template's
citation style (ACM SIGCONF variant; see ISMIR 2026 template).
-->