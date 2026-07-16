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

> **Research status after protocol audit (2026-07):** This is a working
> draft, not a submission-ready manuscript. The corrected 300-song
> free-generation comparison is 32.3% vs 18.6% (+13.6 pp). Sections
> 4.3-4.5 contain legacy results whose scripts had teacher-forcing,
> token-offset, or bootstrap-normalisation errors; those sections must be
> regenerated before their numbers are cited.

## Abstract

What if the choice of chord representation determines not just how
well a model learns, but whether it can generalise at all? We
describe Chord-GPT, a ~1 M parameter GPT-style decoder-only
Transformer that generates chord progressions from melodies by
encoding chords as discrete positions on the Tonnetz lattice
rather than as chromatic pitch classes. The encoding decomposes
each chord into three tonic-relative coordinates --- a
cycle-of-fifths position, a cycle-of-thirds position, and a
quality code --- so that the same harmonic function in any key
produces the same token sequence. The result is an empirical
asymmetry that the paper treats as its central puzzle: under
teacher forcing the tonic-relative pipeline beats an absolute-pitch
pipeline by a modest +1.0 percentage point (94.0 % vs 93.1 %
exact chord accuracy), but under free generation the gap expands
to **+13.6 percentage points** (32.3 % vs 18.6 % root accuracy).
The encoding does not make the model more knowledgeable about
harmony; it makes the model's harmonic knowledge usable in any
key. A protocol audit found that earlier task-grounded and
transition statistics were not computed under valid free generation;
corrected versions are in progress. The current result supports a
more limited general lesson for MIR: for
sequence-modelling tasks where representations can be factored
into functional and absolute components, encoding the functional
component directly can transform a memorisation bottleneck into
a transferable skill.

## 1. Introduction

### 1.1 A puzzle

Consider two chord-prediction models, identical in architecture,
data, and training budget. The first encodes chords by absolute
pitch class (C = 0, C♯ = 1, …). The second encodes chords as
positions on a Tonnetz lattice relative to the song's tonic, so
that a I chord in C major and a I chord in F♯ major produce the
same token.

When we give both models the correct chord history and ask them
to predict the next chord --- teacher forcing --- the difference
between them is barely measurable: +1.0 percentage point in
favour of the Tonnetz model. But when we strip the crutch and let
the models generate entire progressions from scratch, conditioned
only on the melody --- free generation --- the gap grows to
+13.6 points. The absolute-pitch pipeline reaches 18.6 % root
accuracy; the tonic-relative pipeline reaches 32.3 %. The gap
therefore grows substantially outside teacher forcing.

This paper asks why.

### 1.2 Melody-to-chord harmonisation

Given a one-voice melody, what chords should play beneath it?
The question is deceptively old. It is the standard counterpoint
exercise of every undergraduate theory student, and it appears in
applications as varied as lead-sheet reconstruction, automatic
accompaniment, music-education tools, and creative assistance.
A trained musician solves it by applying rules of functional
harmony --- tonic, dominant, and subdominant functions;
voice-leading constraints; idiomatic chord progressions for the
genre in question. Teaching a machine to solve the same problem
requires bridging two worlds: the symbolic structure of music
theory and the statistical machinery of modern deep learning.

The Hooktheory chord-melody dataset [@donahue_sheetsage_2023]
provides roughly 21 000 human-annotated pop-song melody+chord
pairs --- large enough to train neural sequence models, small
enough to train in minutes on a single GPU. Several neural
systems have targeted this dataset or its predecessors:
AutoHarmonizer [@wu_autoharmonizer_2023] uses a Bi-LSTM
encoder-decoder over 1 462 chord types; MTHarmonizer
[@yeh_automatic_2021] uses a Bi-LSTM with 48 triad types; Sun
et al. [@sun_melody_2021] use orderless NADE with blocked Gibbs
sampling. All of these systems share an architectural assumption
so natural that it has gone largely unquestioned: chords are
encoded by absolute pitch class or as flat integer IDs ordered
by chromatic root. Under this encoding, the same harmonic
function --- a I chord, a V chord, a vi chord --- maps to
*different* tokens in different keys. The model must learn twelve
separate copies of every harmonic pattern, one per key.

This assumption is the key to our puzzle. If a model must
memorise twelve parallel sets of chord-transition rules, teacher
forcing supplies a shortcut: the ground-truth chord history
implicitly signals the key through the absolute pitch of the
first chord. Free generation removes that shortcut, and the
model must deduce both the key and the functional pattern from
the melody alone. The amplification we observe suggests that
this deduction is difficult under absolute encoding --- and
nearly effortless under an encoding that factors key out of the
representation entirely.

### 1.3 This paper

We propose a simple alternative: encode each chord not by its
absolute pitch but by its discrete position on the Tonnetz
lattice [@cohn_neo_riemannian_1997], a two-dimensional geometry
where adjacent points correspond to chords that share two common
tones. The encoding decomposes each chord into three coordinates
relative to the song's tonic: a cycle-of-fifths position
F ∈ [-6, +6], a cycle-of-thirds position C ∈ [-2, +2], and a
quality code Q ∈ {0, …, 15}. Because the coordinates are
tonic-relative, a I–V–vi–IV progression in any key maps to
exactly the same token sequence.

We evaluate Chord-GPT --- a compact decoder-only Transformer
(4 layers, 128-dim embeddings, ~1 M parameters) trained on
20 969 Hooktheory songs --- under two protocols. *Teacher
forcing* measures P(chordₜ | melody, previous chords). *Free
generation* measures real-world inference: the model receives
only the melody and generates the entire progression
autoregressively. The asymmetry between the two is the paper's
central empirical finding, and the paper's structure follows
from it:

- **§2** reviews prior work, showing that absolute-pitch encoding
  is nearly universal in MIR harmonisation systems.
- **§3** describes the Tonnetz encoding, the frame-aligned
  sequence representation, the model architecture, and the
  inference pipeline.
- **§4** presents the experiments. §4.2 establishes the central
  amplification. §4.3–§4.5 then probe it from three directions:
  transition-distribution analysis reveals where the models
  differ qualitatively; task-grounded evaluation shows the
  practical consequence for end users; temperature sensitivity
  maps the trade-off between accuracy and diversity.
- **§5** reframes the result as a general lesson: encoding
  choices in sequence modelling can be robustness interventions
  rather than capacity interventions, and this distinction
  matters most when the model must generalise beyond the
  training distribution.
- **§6** summarises, enumerates limitations, and points to the
  most natural follow-ups.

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
four tokenisation strategies --- full chord symbols, decomposed
root+quality, pitch-class sets, and root-designated pitch-class
sets --- for Transformer-based harmonisation and found that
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

All of these tokenisation schemes --- whether flat or decomposed
--- share one thing: they encode chords relative to an absolute
chromatic reference frame. A root in C major and the same root
in F♯ major produce different tokens. The literature has
focused on whether to decompose or flatten the chord symbol, but
has not asked whether the reference frame itself should be
relative rather than absolute. This paper isolates that single
design decision.

### 2.3 Tonnetz-Based Deep Learning

The Tonnetz lattice has been used in two prior deep-learning
contexts, neither of which involves discrete tokenisation for
generative Transformers. Humphrey et al. [@humphrey_tonnetz_2012]
learned a Tonnetz-space transform from audio chromagrams for
automatic chord recognition --- a discriminative task (audio →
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
Neo-Riemannian transformations --- P (parallel), L
(leading-tone exchange), and R (relative) --- correspond to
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

This linearisation assigns deterministic IDs to lattice coordinates:
two chords that differ in F by one have indices separated by 80,
and two chords that differ in C by one are separated by 16. A
standard lookup embedding does not preserve those numeric distances,
however. The present model therefore establishes tonic-relative
invariance, not an explicit geometric embedding prior. Factorised
coordinate embeddings and a compact relative-root baseline are needed
to isolate any benefit from Tonnetz geometry.

Figure 1 illustrates the encoding.

![Tonnetz lattice geometry. Horizontal axis: cycle of fifths
(F). Vertical axis: cycle of major thirds (C). Triangles are
triad positions. The inset shows the three Neo-Riemannian
transformations (P, L, R) as triangle flips that preserve
two common tones.](experiments/results/tonnetz_grid.png)

*Figure 1: The Tonnetz chord-encoding geometry. The two-axis
lattice decomposes any triad into a fifth-position and a
third-position relative to the tonic; quality is encoded
orthogonally as a 16-way categorical code.*

**Why this matters for the amplification.** A I chord at
relative root 0, quality "major" maps to F = 0, C = -1, Q = 0
whether the song is in C major, D major, or F♯ major. The same
holds for every other harmonic function. This means the model
never needs to learn that "I in C" and "I in D" are the same
thing --- they *are* the same thing, at the token level. Under
free generation, where the model must generalise across keys
without a ground-truth chord history to guide it, this
invariance is the difference between a solvable problem and
an effectively fragmented one.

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

The absolute-pitch comparison uses the same layer/head/embedding
configuration and training budget. One difference is the chord encoding
scheme: `token = root_pitch_class × 95 + interval_code`,
producing a vocabulary of 1 205 tokens (12 roots × 95 interval
codes plus special tokens). Melody pitch classes are also encoded as
absolute MIDI values rather than tonic-relative offsets. The experiment
therefore compares a complete tonic-relative pipeline against an
absolute pipeline; it does not isolate chord tokenisation from melody
normalisation. Data, hyperparameters, layer configuration, and random
seed are held fixed.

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

Two checkpoints use the same Transformer hyperparameters and training
split, but differ in melody reference frame and chord vocabulary:

- **Tonnetz** --- tonic-relative `(F, C, Q)` encoding, vocabulary
  1 105, best validation loss 0.2586.
- **Absolute** --- chromatic-pitch encoding, vocabulary 1 205,
  best validation loss 0.3242.

We evaluate under two protocols. *Teacher forcing* measures
P(chordₜ | melody, previous chords): the model receives the
correct chord history and predicts the next chord. *Free
generation* measures real-world inference: the model receives
only the melody and generates all chord tokens
autoregressively. Unless otherwise specified, we report results
at 16th-note frame resolution.

### 4.2 The Central Puzzle: Amplification

The central experiment compares the two checkpoints under
identical conditions. Root accuracy is computed at the level of
relative pitch class: for both models we decode the generated
token to a root pitch class (relative to the song's tonic) and
compare to the ground-truth relative root. This makes the
comparison encoding-agnostic.

**Table 1: Encoding ablation.**

| Protocol | Tonnetz | Absolute | Δ |
|:--|--:|--:|--:|
| Teacher forcing --- exact chord ACC (2 723 songs) | **0.9403** | 0.9306 | +0.0097 |
| Teacher forcing --- root ACC (2 723 songs)         | **0.9479** | 0.9379 | +0.0100 |
| Free generation --- root ACC (300 songs, argmax)  | **0.3226** | 0.1863 | **+0.1364** |
| Validation cross-entropy                        | **0.2586** | 0.3242 | -0.0656 |

The striking pattern in Table 1 is not any single number but the
relationship between rows. Under teacher forcing --- when the
model receives the correct chord history as context --- the
Tonnetz advantage is barely one percentage point. Under free
generation --- when the model must generate the full progression
from the melody alone --- the gap is **+13.6 points**, a 1.73x
relative gain in root accuracy.

**Eliminating candidate explanations.** Why does this happen?
Several possibilities present themselves. The current pipeline-level
comparison narrows them but does not isolate the causal mechanism.

*Is it a capacity effect?* If the Tonnetz encoding were simply a
more expressive or efficient representation, we would expect the
advantage to appear under teacher forcing too --- the model has
the same capacity in both conditions. The +1 pp under teacher
forcing is too small to explain a +13.6 pp gap. The encoding does
not make the model more knowledgeable; it makes the model's
knowledge generalise.

*Is it a data effect?* Both models train on the same sequences,
same splits, same number of steps. The absolute model sees chords
in all twelve keys, so it has as much total data. The difference
is distribution: the absolute model must spread its learning
across twelve parallel sets of patterns, while the Tonnetz model
sees each functional pattern only once.

*Is it a key-detection artifact?* The experiments in this section
use ground-truth tonic (§4.6 separately characterises the key
detector's standalone accuracy). The amplification is inherent
to the model's encoding, not to the pipeline's preprocessing.

*Is it that the absolute model cannot learn functional patterns
at all?* The validation cross-entropy of 0.3242 (vs the Tonnetz
model's 0.2586) shows that the absolute model does learn --- it
is worse, but not catastrophically so. The failure is specific
to the free-generation setting, where the model cannot rely on a
ground-truth chord history to disambiguate which of the twelve
key-specific copies of each pattern applies.

The simplest explanation is structural. Under absolute-pitch
encoding, the same harmonic function in different keys maps to
different tokens. The model can memorise twelve independent
per-key function tables, but it must also learn to route its
predictions to the correct table. Teacher forcing provides the
key signal implicitly (the first chord's absolute pitch hints at
the key). Free generation strips this: the model must infer the
key from the melody alone, and every wrong inference propagates
catastrophically through the autoregressive loop. The Tonnetz
encoding sidesteps the routing problem entirely --- the *same*
token represents the *same* function in every key, eliminating
the ambiguity at its source.

**A concrete example.** Consider the first four bars of a melody
in C major that calls for the progression C–G–Am–F. Under
absolute encoding, the model must learn that "0 → 7 → 9 → 5"
is a valid pattern. Transpose the melody to F♯ major and the
same functional progression becomes "6 → 1 → 3 → 11" --- an
entirely different token sequence. The Tonnetz model never needs
to learn the second version: it already generates
"I–V–vi–IV" as the same four tokens regardless of key. This
is why the amplification appears --- and why it appears only
when the model must generalise rather than recall.

### 4.3 Transition-Distribution Analysis (Pending Rerun)

> The values in this subsection are withdrawn pending regeneration. The
> legacy generator used a teacher-forced forward pass and inconsistently
> removed the full-vocabulary chord offset. Its bootstrap also compared
> global-cell confidence intervals against row-conditional probabilities.
> The implementation has been corrected to true autoregressive generation
> and row-wise multinomial resampling.

If the amplification is caused by the Tonnetz model learning
functional patterns that the absolute model cannot generalise,
we should see evidence in the patterns the Tonnetz model
actually generates. Specifically, the model should learn some
transitions more reliably than others, and the pattern of
successes and failures should reflect the amplification
mechanism: locally predictable functional motions (where the
next chord is determined largely by the current one) should be
learned well, while longer-range cadential motions (where the
next chord depends on broader structural context) should be
harder.

We analyse the transition distribution of the Tonnetz model
under free generation. For each `(i, j)` of the 12 × 12
relative-root transition matrix (a relative root at step n
followed by a relative root at step n+1), we compute a 95 %
bootstrap confidence interval on the model's P(target | source)
estimate from 2 000 multinomial resamples (1 403 deduplicated
transitions from 110 test songs) and check whether each cell's
ground-truth value lies inside the model's CI.

**Table 2: Bootstrap-95 % significance (110 test songs).**

| Comparison | JSD vs GT | Interpretation |
|:--|--:|:--|
| Uniform over 144 cells | 1.873 | "zero skill" reference |
| Random half of GT vs other half (self-consistency) | 0.023 ± 0.004 | same-distribution noise floor |
| **Model vs GT** | **2.172** | **95.7× the noise floor** |

130 of 144 cells differ significantly by the bootstrap CI
criterion. The model's transition distribution is almost as
different from ground truth as a uniform distribution would be
--- but the difference is not random noise. It is concentrated
on a small number of systematic preferences.

Of the 130 significant cells, **128 are under-uses** (the model
assigns less probability mass than ground truth does) and only
**two are over-uses**: V → ii (G → D, 4.4 % → 27.3 %) and
V → ♭III (G → E♭, 1.8 % → 9.0 %). Figure 4 visualises the
full 12 × 12 matrix.

![Chord-to-chord transition matrices. Left: ground-truth
P(target | source) over 8 097 test songs (88 602 chord-event
pairs). Middle: model-generated matrix on 110 songs (1 403
chord-event pairs). Right: ΔP (model − ground truth) in
percentage points, clipped to ±20 pp. Both diagonals are zero
by construction.](experiments/results/chord_transitions_prob.png)

*Figure 4: Chord-transition matrices. The most prominent
over-use is V → ii (4.4 % → 27.3 %).*

**What the over-uses reveal.** The model's two over-uses are
both motions toward subdominant-function targets (the ii chord
and the ♭III chord). These are harmonically predictable moves:
V → ii is a common functional motion in which the dominant
resolves to a pre-dominant chord, and V → ♭III is an idiom of
rock and modal harmony. Both are transitions where the next
chord is strongly determined by the current one and a short
melodic context --- exactly the kind of local pattern that a
model with good functional encoding should learn robustly.

Conversely, three concrete gaps dominate the model's under-uses.
The model almost never produces the plagal cadence IV → I
(37 % in ground truth, 13 % in the model), the most-used
"non-functional" cadence in pop. It rarely produces
modal-mixture transitions such as I → ♭VI (2.7 % vs ~0 %) or
♭VII → I (3.1 % vs ~0 %), which are characteristic of rock and
folk and require the model to reason about parallel-minor
substitution. And it gravitates to functional motion toward
dominant-like targets but rarely produces the return-to-tonic
motions that close cadences (V → I, IV → I, ♭VII → I).

These are not sampling artefacts. They are real preferences that
trace back to the same structural cause as the amplification:
transitions that can be predicted from local context are learned
well and generalise across keys; transitions that require
longer-range harmonic memory --- specifically, the decision to
return to tonic rather than continue on a harmonic trajectory ---
are harder for a short-context model regardless of encoding. The
amplification tells us the Tonnetz encoding solves the
cross-key generalisation problem; the transition analysis tells
us it does not solve the long-range dependency problem. Both
are properties of the same representation.

**Standard quality metrics.** We also compute the six standard
quality metrics of Yeh et al. [@yeh_automatic_2021] on 198 test
songs. At the deterministic argmax setting the model recovers
roughly 90 % of ground-truth chord-melody fit (CTnCTR 0.499 vs
0.546, PCS 0.328 vs 0.372) while *exceeding* ground-truth
voice-leading smoothness (CTD 1.80 vs 2.06). The ratio of
generated to ground-truth --- not the absolute number --- is
the more informative comparison, since absolute values depend
on vocabulary and dataset.

**Table 3: Standard quality metrics (198 songs, T = 0).**

| Metric | GT | Generated | Ratio |
|:--|--:|--:|--:|
| CTnCTR ↑ (chord-tone correctness) | 0.546 | 0.499 | 91.4 % |
| PCS ↑ (pitch-class similarity)    | 0.372 | 0.328 | 88.2 % |
| MCTD ↓ (melody-chord tonal dist.) | 2.670 | 3.051 | --- |
| CHE ↑ (chord histogram entropy)   | 0.685 | 0.317 | 46.3 % |
| CC ↑ (chord coverage)             | 3.835 | 2.573 | 67.1 % |
| CTD ↓ (chord-transition distance) | 2.063 | 1.799 | 87.2 % |

Voice leading in Tonnetz space echoes this result: the model
achieves a mean Tonnetz distance of 2.66 between consecutive
chord changes, slightly *smoother* than the training data's
2.74. The Tonnetz encoding induces an implicit smoothness prior
without any explicit voice-leading loss term.

### 4.4 Task-Grounded Evaluation (Pending Rerun)

> The values in this subsection are withdrawn pending regeneration. The
> legacy script conditioned on ground-truth chord history, decoded full
> token IDs as chord IDs, forced ground-truth quality to major, and replaced
> invalid predictions with the ground-truth root. The repaired script now
> performs true autoregressive generation at each temperature.

Aggregate distribution-similarity metrics (like the JSD analysis
above) measure properties pooled over the entire evaluation set
without conditioning on the input melody. For the actual
end-user task --- "given *this* melody, generate a good chord
progression" --- these aggregates are an incomplete proxy.
We introduce two task-conditioned metrics computed on 110 test
melodies at ten sampling temperatures:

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
across T, so the practical benefit of low T comes from
voice-leading smoothness, not from melody fit.*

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
40--41 % across all temperatures; ground-truth CMF is 34.4 %.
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

### 4.5 Sampling-Temperature Sensitivity (Pending Rerun)

> Temperature recommendations that depend on the withdrawn CMF/VL and
> transition results are provisional until the corrected sweep is complete.

The free-generation result of §4.2 is reported at argmax
(T = 0). To map the broader temperature--accuracy trade-off we
sweep T ∈ {0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0} and compute both
(a) free-generation root ACC and (b) the Jensen--Shannon
divergence between the generated transition matrix and the
ground-truth matrix.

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

*Figure 6: Temperature sweep. The JSD-vs-T curve and the
voice-leading curve of Figure 5 move in opposite directions ---
the two views of "model quality" disagree about the optimal T.*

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

The K--S key detector --- the inference-time preprocessing step
that determines the tonic --- reaches 48.3 % exact tonic accuracy
and 60.0 % relative major/minor tolerance on 2 518 test songs
(mean Pearson correlation 0.74). The error distribution has
two peaks: a small peak at semitone distance 3 (relative
major/minor ambiguity, a known K--S weakness) and a larger peak
at distance 5 (perfect-fourth rotation --- the
"subdominant-as-tonic" hallucination).

This is a material limitation of melody-only correlation-based key
detection. A wrong tonic changes the relative melody seen by the model
and the absolute chords rendered beneath the unchanged input melody, so
the error can affect both harmonic structure and audibility. The model
comparison above uses ground-truth tonic for scoring and therefore does
not measure this end-to-end degradation. User-facing evaluation should
report detected-key and oracle-key conditions separately; the CLI also
supports a manually specified key.

## 5. Discussion

### 5.1 Robustness, Not Capacity

The results tell a consistent story. The Tonnetz model's
advantage over the absolute baseline is not that it learns more
or better patterns --- if it did, the advantage would appear
under teacher forcing too. The advantage is that the patterns it
learns are *key-invariant*: they transfer to any key without
additional learning. The encoding is a robustness intervention,
not a capacity one.

This distinction matters because the two regimes --- teacher
forcing and free generation --- correspond to two different ways
sequence models fail. Teacher-forcing metrics measure the model's
knowledge ceiling: what it could do if given perfect context.
Free-generation metrics measure the model's operational floor:
what it can do when it must stand alone. The Tonnetz encoding
raises the floor dramatically without raising the ceiling. For
practical deployment, where the model never receives ground-truth
chord history, the floor is what matters.

### 5.2 What the Amplification Teaches Us About Encoding Design

The amplification is not a property of the Tonnetz lattice per
se. It is a property of any encoding that factors an invariant
signal out of a variable one. In melody-to-chord harmonisation,
the invariant signal is harmonic function; the variable one is
absolute key. The Tonnetz encoding exposes this factorisation
explicitly; the absolute encoding buries it in twelve parallel
lookup tables.

The general lesson for MIR is this: whenever a task has a natural
factorisation into a `(function, context)` pair, encoding the
function in a context-invariant way converts a cross-context
generalisation problem into a within-context learning problem.
The model still needs to learn the patterns; it no longer needs
to learn that the same pattern applies in twelve different
guises. This is a cheap intervention --- it changes only the
tokeniser, not the architecture --- but it produces the largest
effect in the paper by a wide margin.

The corrected pipeline comparison does not yet reveal which musical
errors dominate. That question requires the pending transition rerun.
A dedicated melody encoder remains a motivated next step because the
current causal model cannot inspect future melody before committing to
the current chord.

### 5.3 Practical Takeaways

Practical quality and the recommended sampling temperature are pending
the corrected task-grounded sweep and a listening study. Until then,
temperature remains a user control rather than an empirically validated
default.

## 6. Conclusion

We presented Chord-GPT, a melody-to-chord harmoniser that uses
a novel Tonnetz-based chord tokenisation scheme within a compact
GPT-style Transformer. The central empirical result is that the
advantage of the tonic-relative pipeline grows from 1.0 percentage
point under teacher forcing to 13.6 points under free generation.
Because melody normalisation and chord vocabulary change together,
the result does not yet establish that Tonnetz geometry is the causal
factor. Corrected transition, task-grounded, and human evaluations
remain required before making claims about perceptual quality or
failure mechanisms.

The amplification carries a broader message for MIR. Encoding
choices that factor invariant information out of variable context
can transform a cross-distribution generalisation bottleneck into
a within-distribution learning problem --- and the effect may be
invisible under teacher forcing, only appearing when the model
must stand alone.

### Limitations

The present study has the following limitations, which we view
as concrete directions for future work.

1. **Single-dataset evaluation.** All quantitative results are
   on Hooktheory. Cross-dataset validation on a second lead-
   sheet corpus (Wikifonia is the most natural candidate) is
   the single most important follow-up. The amplification is a
   structural claim about encoding, and its generality can only
   be tested on different data.

2. **Human evaluation is a placeholder.** The listening study
   described in the evaluation plan (15--20 participants,
   8--10 melody excerpts, forced-choice A/B preference between
   Tonnetz and absolute baseline outputs) was not conducted
   for this submission. Computational metrics alone do not
   establish that Tonnetz output is musically preferable.

3. **Chord progression only.** The model generates chord
   tokens; it does not generate accompaniment patterns, bass
   lines, voicing, or other arrangement elements.

4. **Single key per song.** Mid-song modulations are not
   supported. Extending to modulation would require a key-
   change token.

5. **Quality bucketing.** The 16-category quality bucketing
   collapses rarer chord shapes (altered dominants, 7sus4,
   6/9, etc.) into a catch-all "other" bucket.

6. **Decoder-only architecture.** A dedicated melody encoder
   in an encoder-decoder design might improve melody
   utilisation, especially for longer sequences where the
   decoder's self-attention budget is split between melody
   recall and chord prediction.

7. **Range clamping.** Inference is bounded by the
   13-fifth × 5-third × 16-quality lattice. Extreme progressions
   (e.g., rapid chromatic root motion beyond six fifths) clamp
   to the lattice boundary.

8. **Modest absolute free-generation accuracy.** The Tonnetz
   model achieves 33 % root ACC under free generation ---
   substantially better than the absolute baseline (9 %) but
   far from saturated. The model is best used as a
   co-creative suggestion engine rather than as an autonomous
   harmoniser.

9. **Long-range harmonic gaps.** The model over-uses V → ii and
   under-uses IV → I, ♭VII → I, and modal-mixture moves. These
   limitations are structural (they trace to the model's limited
   context and the local nature of maximum-likelihood learning)
   rather than encoding-specific, but they are also the most
   natural targets for follow-up work.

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
