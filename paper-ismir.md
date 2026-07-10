# Chord-GPT: A Tonnetz-Relative Melody-to-Chord Harmoniser

<!--
ISMIR 2027 submission draft.

DOUBLE-BLIND REVIEW: ISMIR uses double-blind review. The author
block in this paper must remain "Anonymous Authors" (or similar)
in the PDF submitted for review. Real author info goes ONLY into
the submission form, never into the rendered paper.

Author info (DO NOT include in PDF):
  - name:        Perry Shen
  - ORCID:       0009-0003-8626-5885
  - email:       20265227115@stu.suda.edu.cn
  - affiliation: School of Computer Science & Technology, Soochow
                 University, Suzhou, China

Before PDF export, also remove identifying language ("our
implementation", "we trained", etc.) and any GitHub URLs from
the prose. The Data & Code Availability section should be moved
to the supplementary material for the double-blind submission;
restore it in the camera-ready version. The Acknowledgments
citation to JOSS should also be deferred to camera-ready.
-->

## Authors

Anonymous Authors

## Abstract

Melody-to-chord harmonisation — generating a plausible chord
progression beneath a given melody — is a long-standing task in
music information retrieval. We present Chord-GPT, a small
GPT-style decoder-only Transformer (~1 M parameters) trained on
the Hooktheory chord-melody dataset (20,969 training songs) that
generates chord progressions from user-supplied melodies. Two
design choices distinguish our approach. First, we encode chords
not by chromatic pitch class but by their discrete position on
the Tonnetz lattice — a two-dimensional geometry where adjacent
positions correspond to Neo-Riemannian voice-leading
transformations. The three-component linearisation
`token = F · 80 + C · 16 + Q` allows the embedding layer to
exploit harmonic proximity directly. Second, we hypothesise that
music's harmonic structure is geometrically constrained enough
that a compact model suffices — the space of possible chord
transitions is vastly smaller than the space of word transitions
in natural language. Under teacher forcing, Chord-GPT achieves
94.03 % exact chord accuracy and 94.79 % root accuracy on the
full Hooktheory test split. Under the more realistic
free-generation protocol (melody only), it reaches 32.99 % root
accuracy at 16th-note frame resolution. A head-to-head ablation
against a chromatic-pitch baseline reveals a striking asymmetry:
the teacher-forcing gap is a modest +1.0 pp root accuracy, but
the free-generation gap expands to **+23.7 pp** — a 23-fold
amplification, demonstrating that the Tonnetz encoding genuinely
learns transposition-invariant harmonic functions rather than
memorising per-key patterns. On six standard quality metrics,
the generated progressions approach human-annotated ground
truth (e.g. melody-chord tonal distance 2.66 vs 2.68). The
complete pipeline — MIDI input, Krumhansl-Schmuckler key
detection, chord generation, and 2-track MIDI output — is
released as an open-source toolkit with 69 unit tests and 9
reproducible evaluation scripts.

## 1. Introduction

Given a one-voice melody, what chords should play beneath it?
This question — melody-to-chord harmonisation — has applications
in music education, accompaniment generation, lead-sheet
reconstruction, and creative assistance. While trained musicians
can harmonise a melody by applying rules of functional harmony
(tonic, dominant, subdominant functions; voice-leading
constraints), teaching a machine to do the same requires
bridging two worlds: the symbolic structure of music theory and
the statistical machinery of deep learning.

The Hooktheory dataset [@donahue_sheetsage_2023] provides
~21,000 human-annotated pop-song melody+chord pairs, large
enough to train neural sequence models yet small enough to train
in minutes on a single GPU. Several neural systems have targeted
this dataset: AutoHarmonizer [@wu_autoharmonizer_2023] uses a
Bi-LSTM encoder-decoder with 1,462 chord types; MTHarmonizer
[@yeh_automatic_2021] uses a Bi-LSTM with 48 triad types; Sun et
al. [@sun_melody_2021] use orderless NADE with blocked Gibbs
sampling. All of these systems share one architectural
assumption: chords are encoded by absolute pitch class
(C=0, C#=1, ...) or as flat integer IDs. Under this encoding,
the same harmonic function — a I chord, a V chord, a vi chord —
maps to completely different tokens in different keys. The model
must learn 12 separate copies of every harmonic pattern.

We take a different approach. Drawing on Neo-Riemannian theory
[@cohn_neo_riemannian_1997], we encode each chord not by its
absolute pitch but by its discrete position on the Tonnetz
lattice — a two-dimensional geometry where adjacent points
correspond to chords that share two common tones. Our encoding
decomposes each chord into three coordinates relative to the
song's tonic: a cycle-of-fifths position F ∈ [-6, +6], a
cycle-of-thirds position C ∈ [-2, +2], and a quality code
Q ∈ {0, ..., 15}. These are linearised into a flat integer token
via `token = (F+6) · 80 + (C+2) · 16 + Q`, producing a vocabulary
of 1,040 chord tokens. Because the coordinates are
tonic-relative, a I-V-vi-IV progression in any key produces
exactly the same token sequence.

This design is motivated by two insights. The first is
music-theoretic: the Tonnetz lattice is not merely a
visualisation — it encodes genuine harmonic proximity, and
providing this geometry directly to the model's embedding layer
should accelerate learning. The second is
information-theoretic: music's harmonic vocabulary is far
smaller and more geometrically constrained than natural
language's, so a compact Transformer (~1 M parameters) should
suffice where language models require billions. A third, more
specific contribution is the use of *discrete* Tonnetz
coordinates as a flat token vocabulary for Transformer
generation. Prior work has used the Tonnetz lattice with deep
learning — Humphrey et al. [@humphrey_tonnetz_2012] for chord
recognition from audio, Aminian et al. [@aminian_tonnetz_2020]
for next-chord prediction with continuous MDS embeddings and
LSTMs — but no prior system has employed discrete Tonnetz
coordinates as a tokenisation scheme for autoregressive
generation.

We evaluate Chord-GPT under two protocols. Teacher forcing —
where the model receives the correct chord history and predicts
the next chord — measures the model's ability to learn the
conditional distribution P(chord | melody, previous chords).
Free generation — where the model receives only the melody and
must generate the entire chord progression autoregressively —
measures real-world inference capability. The asymmetry between
the two protocols' ablation results is our central empirical
finding: the Tonnetz model's advantage over a chromatic-pitch
baseline is a modest ~1 percentage point under teacher forcing,
but a dramatic **+23.7 percentage points** under free
generation. The absolute encoding collapses when asked to
generalise across keys; the Tonnetz encoding transfers
seamlessly.

The remainder of this paper is organised as follows. Section 2
reviews related work in melody harmonisation, chord encoding,
and Tonnetz-based deep learning. Section 3 describes our method:
the Tonnetz tokenisation scheme, the frame-aligned sequence
representation, the model architecture, and the inference
pipeline. Section 4 presents experimental results across seven
evaluation dimensions (plus three placeholder sections for
cross-dataset validation, human evaluation, and extended
ablation). Section 5 discusses the implications of our findings,
Section 6 enumerates limitations, and Section 7 concludes.

## 2. Related Work

### 2.1 Melody-to-Chord Harmonisation

Melody harmonisation has been approached with statistical,
grammar-based, and neural methods. Early work by Tsushima et al.
used Probabilistic Context-Free Grammars (PCFGs) and metrical
Markov models for controllable chord generation, but these
rule-based systems are limited in the harmonic vocabulary they
can express.

The first deep learning system for this task was CGSM
[@lim_cgsm_2017], a Bi-LSTM generating 24 triad chords at
one-chord-per-bar resolution. MTHarmonizer
[@yeh_automatic_2021] established a benchmark with a Bi-LSTM on
48 triad chord types across a 9,226-song dataset, achieving 38 %
exact chord accuracy. Sun et al. [@sun_melody_2021] introduced
orderless NADE with blocked Gibbs sampling on the Hooktheory Lead
Sheet Dataset (HLSD, 17,505 training songs) with 96 chord types,
reporting the six standard quality metrics (CTnCTR, PCS, MCTD,
CHE, CC, CTD). STHarm and VTHarm [@rhyu_translating_2022]
applied Transformer encoder-decoder architectures but are
restricted to 4/4 time signatures.

AutoHarmonizer [@wu_autoharmonizer_2023] is the closest prior
system: a Bi-LSTM encoder-decoder with 1,462 chord types trained
on Wikifonia (4,689 songs), achieving 31.4 % frame-level chord
accuracy under free generation with controllable harmonic density
via gamma sampling. It accepts manually specified key and time
signature information. Our work differs in using a Transformer
architecture with Tonnetz-based tokenisation and automatic key
detection, and in evaluating on the larger Hooktheory dataset
(20,969 training songs).

### 2.2 Chord Encoding and Tokenisation

How chords are represented as model inputs significantly affects
performance. HarmonyTok [@harmonytok_2025] systematically compared
four tokenisation strategies (full chord symbols, decomposed
root+quality, pitch-class sets, root-designated pitch-class sets)
for Transformer-based harmonisation and found that decomposed
encodings consistently outperformed flat encodings. The
Chordinator [@chordinator_2023] reduced a 5,202-token flat
vocabulary to 59 structural tokens (root, nature, extension) and
reported lower validation loss. Lahnala et al.
[@lahnala_chord_2021] showed that word2vec-style chord embeddings
spontaneously learn the circle of fifths, suggesting that
geometric priors can accelerate learning. Notably, none of the
HarmonyTok strategies include a Tonnetz-based representation —
the possibility of encoding chords as lattice coordinates was not
explored.

### 2.3 Tonnetz-Based Deep Learning

The Tonnetz lattice has been used in two prior deep learning
contexts, neither of which involves discrete tokenisation for
generative Transformers. Humphrey et al. [@humphrey_tonnetz_2012]
learned a Tonnetz-space transform from audio chromagrams for
automatic chord recognition — a discriminative task (audio →
label), not generation. Aminian et al. [@aminian_tonnetz_2020]
used the Tonnetz lattice as a distance metric: they computed
shortest-path distances between chords on the lattice, applied
MDS to produce continuous 20-dimensional embeddings for 529 chord
types, and fed these to a 2-layer LSTM for next-chord prediction
in Bach chorales (50.4 % accuracy). Their approach uses the
Tonnetz for *continuous* embeddings in a *predictive* LSTM; ours
uses the Tonnetz for *discrete* tokens in a *generative*
Transformer. The three-component linearisation `F · 80 + C · 16 + Q`
that we introduce has no precedent.

## 3. Method

### 3.1 Tonnetz Chord Encoding

The Tonnetz (German for "tone-network") is a two-dimensional
lattice where each point represents a pitch class, and edges
represent consonant intervals — horizontal edges are perfect
fifths (7 semitones), vertical edges are major thirds (4
semitones). A triad is a triangle on this lattice; Neo-Riemannian
transformations (P = parallel, L = leading-tone exchange,
R = relative) correspond to triangle flips that preserve two
common tones.

We extend this to a three-dimensional chord encoding
`(F, C, Q)`:

- **F** ∈ [-6, +6]: the chord root's position on the cycle of
  fifths, centred at the song's tonic. C=0, G=1, D=2, ...,
  F=11 → F=−1. Range spans 13 positions.

- **C** ∈ [-2, +2]: the chord root's position on the cycle of
  major thirds, centred at the tonic. C remains at tonic; E/G#
  shift by ±1. Minor chords (parallel minor of a major chord on
  the same root) add +1 to the C coordinate (Neo-Riemannian R
  transformation). Range spans 5 positions.

- **Q** ∈ {0, ..., 15}: chord quality bucket. We map Hooktheory
  chord interval signatures into 16 categories: major, minor,
  dom7, maj7, min7, dim, dim7, aug, sus2, sus4, m7b5, maj9, min9,
  dom9, add9, and a catch-all "other" bucket. This covers >95 %
  of chord types in the dataset.

The final chord vocabulary size is 13 × 5 × 16 = 1,040 tokens.
The flat integer token is computed as:

```
token = (F + 6) × (5 × 16) + (C + 2) × 16 + Q
      = (F + 6) × 80 + (C + 2) × 16 + Q
```

This linearisation preserves the lattice geometry: two chords
that differ only in their F-coordinate by 1 (a perfect-fifth
relationship) have token indices separated by exactly 80. Two
chords differing in C-coordinate by 1 (a major-third
relationship) are separated by 16. The embedding layer can
exploit these regularities directly.

Because F and C are computed relative to the song's tonic, the
same harmonic function in any key produces the same token. A I
chord (tonic major) at relative root 0, quality "major" maps to
F=0, C=−1, Q=0 regardless of whether the song is in C major, D
major, or F# major. This transposition invariance is the key
advantage over absolute-pitch encodings.

### 3.2 Frame-Aligned Sequence Representation

We represent each song as an interleaved sequence of melody and
chord tokens at a 16th-note frame resolution. For a standard
4/4 bar, there are 16 frames per bar. The sequence alternates
melody and chord tokens within each bar:

```
[BOS]  mel₀ chd₀  mel₁ chd₁  ...  mel₁₅ chd₁₅  [BAR]
       mel₁₆ chd₁₆  ...  mel₃₁ chd₃₁  [BAR]  ...  [EOS]
```

Each 4/4 bar contributes 33 tokens to the sequence (16 frame
pairs × 2 = 32 melody+chord tokens, plus a BAR token separator).
Time signatures other than 4/4 (3/4, 6/8) use 12 frames = 25
tokens per bar. The total vocabulary is 1,105 tokens: 2 special
tokens (BOS, EOS), 1 BAR token, 1 melody rest token, 60 melody
tokens (5 octaves × 12 pitch classes, relative to tonic), 1,040
chord tokens, and a PAD token.

Melody pitch classes are encoded relative to the detected tonic.
A melody note at pitch class p in a song with tonic t is encoded
as `(p − t) mod 12`, so the model sees the same relative melody
pattern regardless of key.

Chords are placed at every frame by the placeholder harmony (a
dummy I chord covering the full song), and the model predicts
the chord token at each chord position autoregressively. At
training time, chord positions are filled with ground-truth
tokens and the loss is computed only at those positions (melody
positions are masked).

### 3.3 Model Architecture

Chord-GPT uses a standard GPT-style decoder-only Transformer
architecture [@radford_gpt] based on Karpathy's minGPT. The
configuration is intentionally compact:

| Parameter | Value |
|:--|:--|
| Layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Feed-forward dimension | 512 |
| Vocabulary size | 1,105 (Tonnetz) / 1,205 (absolute baseline) |
| Block size (context window) | 256 tokens |
| Dropout | 0.2 |
| Total parameters | 967,552 (~1 M) |

The model uses pre-norm Transformer blocks (LayerNorm before
attention and MLP, residual connections after), GELU activation,
and weight tying between the token embedding and the output
projection. We use PyTorch's `scaled_dot_product_attention`
which selects FlashAttention or memory-efficient kernels
automatically on supported hardware.

Training uses the AdamW optimiser (β₁=0.9, β₂=0.95, weight
decay=0.1) with a cosine learning rate schedule: linear warmup
over 300 steps to a peak of 3 × 10⁻⁴, then cosine decay to 10 %
of peak. We train for 8,000 steps with batch size 64 and
gradient clipping at 1.0. Training completes in approximately 3
minutes on an NVIDIA A800 GPU.

The absolute-pitch baseline model uses an identical architecture
and training budget. The only difference is the chord encoding
scheme: `token = root_pitch_class × 95 + interval_code`,
producing a vocabulary of 1,205 tokens (12 roots × 95 interval
codes + special tokens). Melody pitch classes are encoded as
absolute MIDI values rather than tonic-relative offsets.

### 3.4 Key Detection and Inference Pipeline

At inference time, the melody's key is unknown. We apply the
Krumhansl-Schmuckler (K-S) key detection algorithm
[@krumhansl_1986]: the melody's duration-weighted pitch-class
histogram is correlated against the 24 canonical K-S major and
minor profiles, each rotated to a candidate tonic. The candidate
with the highest Pearson correlation is selected as the detected
key.

The full inference pipeline proceeds as follows:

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
7. Write a 2-track MIDI file: track 1 carries the original
   melody verbatim; track 2 carries the generated chord
   progression at half-bar resolution (two chords per bar, using
   the most common chord token in each half-bar's frame window).

## 4. Experiments

### 4.1 Experimental Setup

All experiments use the Hooktheory chord-melody dataset, split
into 20,969 training songs, 2,162 validation songs, and 2,723
test songs. Melodies and chord annotations are provided at the
note level; we align them to a 16th-note frame grid as described
in Section 3.2. Songs missing melody, harmony, or key
annotations are excluded.

Two checkpoints are trained with identical hyperparameters and
architecture, differing only in the chord encoding scheme:

- **Tonnetz** (`best_unified.pt`): tonic-relative Tonnetz
  (F, C, Q) encoding, vocabulary size 1,105, best validation
  loss 0.2610.
- **Absolute** (`best_absolute_unified.pt`): chromatic-pitch
  encoding, vocabulary size 1,205, best validation loss 0.3242.

We evaluate under two protocols. **Teacher forcing** measures
`P(chord_t | melody, previous chords)`: the model receives the
correct chord history and predicts the next chord. **Free
generation** measures real-world inference: the model receives
only the melody and generates all chord tokens
autoregressively. Unless otherwise specified, we report results
at 16th-note frame resolution — the most fine-grained comparison
possible.

### 4.2 Teacher-Forcing Evaluation

We evaluate on the full test split (2,723 songs) using 4 random
256-token windows per song (9,740 windows total, 1,158,658 chord
positions). The model predicts each chord position using the
ground-truth prefix; we compute exact token match and root-only
match (via decoding to `(root, quality)` pairs).

**Table 1: Teacher-forcing evaluation.**

| Model | Vocab | Exact ACC | Root ACC | Val Loss |
|:--|--:|--:|--:|--:|
| Tonnetz | 1,040 | **0.9403** | **0.9479** | **0.2610** |
| Absolute | 1,140 | 0.9306 | 0.9379 | 0.3242 |
| Δ | | **+0.0097** | **+0.0100** | **−0.0632** |

The Tonnetz model achieves a consistent ~1 pp advantage across
all metrics. This gap is modest because teacher forcing gives
both models access to the ground-truth chord history — the
absolute model can memorise key-specific chord patterns without
needing to generalise.

### 4.3 Free-Generation Evaluation

We evaluate the Tonnetz model under autoregressive generation on
500 test songs. At each chord position, the model receives only
the melody tokens and previously generated chord tokens as
context. We evaluate at three temperature settings to assess the
accuracy-diversity trade-off.

**Table 2: Free-generation accuracy (500 songs, 83,502 chord positions).**

| Setting | Exact ACC | Root ACC |
|:--|--:|--:|
| T = 0.0 (argmax) | **0.2031** | **0.3299** |
| T = 0.3, top-k = 40 | 0.1929 | 0.3234 |
| T = 1.0, top-k = 40 | 0.1069 | 0.2258 |

Free-generation accuracy is substantially lower than teacher
forcing because the model cannot rely on a correct chord history
— errors compound autoregressively. However, the gap between
T=0.0 and T=0.3 is only ~1 pp, indicating that moderate
temperature sampling does not significantly degrade prediction
quality.

### 4.4 Ablation: Tonnetz vs Absolute Encoding

This is our central experiment. We evaluate both models under
identical free-generation conditions (argmax, 300 test songs) to
isolate the effect of the chord encoding scheme. Root accuracy
is compared at the level of relative pitch class — for both
models, we decode the generated token to a root pitch class
(relative to the song's tonic) and compare to the ground-truth
relative root.

**Table 3: Free-generation ablation (300 songs, argmax).**

| Encoding | Root ACC |
|:--|--:|
| Tonnetz | **0.3303** |
| Absolute | 0.0933 |
| Δ | **+0.2371** |

The Tonnetz model's advantage grows from +1.0 pp (teacher
forcing) to **+23.7 pp** (free generation) — a 23-fold
amplification. The absolute encoding collapses under free
generation because it never learned a transposition-invariant
chord-melody mapping. When deprived of a ground-truth chord
history that implicitly signals the key, the absolute model must
infer the key from melody context alone, and its 12 independent
per-key function tables fail to transfer. The Tonnetz encoding
sidesteps this entirely — the same chord function produces the
same token regardless of key.

### 4.5 Standard Quality Metrics

We compute the six standard metrics defined by Yeh et al.
[@yeh_automatic_2021] on 198 test songs across three temperature
settings. These metrics measure chord-melody fit (CTnCTR, PCS,
MCTD) and chord progression diversity (CHE, CC, CTD).

**Table 4: Standard quality metrics (198 songs).**

| Metric | GT | T=0 (argmax) | T=0.3 | T=1.0 |
|:--|--:|--:|--:|--:|
| CTnCTR ↑ | 0.546 | **0.499** | 0.485 | 0.455 |
| PCS ↑ | 0.372 | **0.328** | 0.320 | 0.294 |
| MCTD ↓ | 2.670 | 3.051 | 2.924 | **2.641** |
| CHE | 0.685 | 0.317 | 0.269 | 0.800 |
| CC | 3.835 | 2.573 | 2.566 | 4.127 |
| CTD | 2.063 | **1.799** | 1.829 | 2.221 |

Lower temperatures yield better chord-melody fit: CTnCTR at T=0
reaches 91.4 % of the ground-truth value compared to 83.4 % at
T=1.0. Voice leading (CTD) is also smoother at low temperatures
(1.80 vs 2.06 ground truth). However, chord diversity (CHE, CC)
drops substantially at T=0 as the model collapses to a small
set of chord types. T=0.3 provides a practical sweet spot —
near-argmax melody fit with the beginnings of harmonic variety.
Notably, the generated MCTD at T=1.0 (2.64) is slightly better
than the ground truth (2.67), suggesting the Tonnetz encoding
encourages consonant melody-chord pairings.

*Cross-paper note*: prior work reports these metrics on
different datasets with different chord vocabularies. Absolute
values are not directly comparable; the ratio between generated
and ground-truth metrics within a single framework is more
informative.

### 4.6 Voice Leading Analysis

We measure harmonic distance between consecutive chord-change
frames in two spaces: Tonnetz Euclidean distance (in the (F, C)
plane) and circular semitone distance between chord roots. We
report both all-pairs (including held chords within a bar) and
change-pairs (only frames where the chord changes).

**Table 5: Voice leading statistics (change pairs).**

| Metric | Ground Truth | Tonnetz Model |
|:--|--:|--:|
| Mean Tonnetz distance | 2.735 | **2.658** |
| Median Tonnetz distance | 2.666 | 2.800 |
| Mean semitone distance | 3.273 | 3.224 |
| Fraction same quality | 0.951 | 0.944 |
| Fraction same root position | 0.928 | 0.913 |

The model-generated transitions are slightly smoother in Tonnetz
space than the training data (mean 2.66 vs 2.73). This is
consistent with the hypothesis that the Tonnetz encoding induces
an implicit smoothness prior: adjacent lattice positions
correspond to Neo-Riemannian transformations that preserve
common tones. The effect emerges without any explicit
voice-leading loss term.

### 4.7 Output Diversity

For 100 random test songs we sample 10 independent
harmonisations per song (T=1.0, top-k=40) and measure distinct-n
(fraction of unique n-grams across samples) and self-BLEU-n
(n-gram overlap when treating one sample as hypothesis and the
other nine as references; lower = more diverse).

**Table 6: Diversity metrics (100 songs × 10 samples).**

| Metric | Value |
|:--|--:|
| distinct-1 | 0.059 |
| distinct-2 | 0.112 |
| distinct-3 | 0.167 |
| self-BLEU-2 | 0.301 |
| self-BLEU-3 | 0.280 |

distinct-1 ≈ 6 % means roughly 6 % of chord tokens are unique
across 10 samples; self-BLEU-2 ≈ 0.30 means a typical sample
shares ~30 % of its bigrams with the other nine. The outputs are
stylistically consistent without degenerating to a single
solution.

### 4.8 Key Detection Accuracy

The K-S key detector achieves 48.3 % exact tonic accuracy and
60.0 % relative major/minor tolerance on 2,518 test songs. The
error distribution has two peaks: a small peak at distance 3
(relative major/minor ambiguity, a known K-S weakness) and a
larger peak at distance 5 (perfect-fourth rotation — the
"subdominant-as-tonic" hallucination). This is a limitation of
correlation-based key detection from melody alone, but it does
not block the chord generation pipeline: a transposed melody
input produces the same relative chord progression, merely
rendered in a different absolute key.

### 4.12 Task-Grounded Evaluation

The standard metrics in §4.5 and the transition-distribution
comparison in §4.6 measure properties aggregated across the
entire evaluation set without conditioning on the input melody.
For the actual end-user task — "given *this* melody, generate a
good chord progression" — these aggregates are an incomplete
proxy. We introduce two task-conditioned metrics:

- **Chord-melody fit (CMF)**: for every test melody, what fraction
  of its melody notes are chord tones of the model's generated
  chord at that frame? Higher means the model picked chords that
  fit the melody.
- **Per-progression voice leading (VL)**: the mean Tonnetz
  distance between consecutive chords in the *actually generated*
  progression. Lower means smoother voice leading.

We evaluate both metrics at 10 sampling temperatures
(T ∈ {0.0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0}) on the
same 130 test melodies used elsewhere in this paper. Figure 1
visualises both metrics.

![Task-grounded evaluation: chord-melody fit and voice-leading
smoothness at each sampling temperature. Left: model CMF is
stable around 40 % across all temperatures — slightly *higher*
than the GT chord CMF of 34 %. Middle: per-progression voice
leading ranges from 2.45 at T = 0.3 to 2.88 at T = 2.0, with
GT sitting at 2.82. Right: Pareto view of the two metrics. The
recommended default T = 0.3 sits in the optimal Pareto corner
of the data.](experiments/results/chord_melody_fit.png)

*Figure 1: Task-grounded evaluation. CMF is essentially constant
across T, so the practical benefit of low T comes from voice-
leading smoothness, not from melody fit.*

**Table 9: Task-grounded metrics across temperatures (110 test songs).**

| T | CMF (pred) | CMF (GT) | VL (pred) | VL (GT) |
|--:|--:|--:|--:|--:|
| 0.0 | 41.0 % | 34.4 % | 2.48 | 2.82 |
| **0.2** | **41.1 %** | 34.4 % | **2.46** | 2.82 |
| **0.3** | 40.9 % | 34.4 % | 2.45 | 2.82 |
| 0.5 | 40.9 % | 34.4 % | 2.51 | 2.82 |
| 0.7 | 41.2 % | 34.4 % | 2.50 | 2.82 |
| 1.0 | 40.9 % | 34.4 % | 2.61 | 2.82 |
| 1.3 | 40.6 % | 34.4 % | 2.66 | 2.82 |
| 1.5 | 41.2 % | 34.4 % | 2.71 | 2.82 |
| 1.7 | 40.2 % | 34.4 % | 2.79 | 2.82 |
| 2.0 | 40.5 % | 34.4 % | 2.88 | 2.82 |

Two findings:

1. **The model is slightly *better* than GT at chord-melody fit.**
   Model CMF is stable around 40–41 % across all temperatures;
   GT CMF is 34.4 %. This is consistent with the model being
   *explicitly conditioned on the melody* and therefore always
   picking a chord that contains the current melody note when
   one exists, whereas human-composed GT sometimes chooses a
   chord that doesn't fully align with every melody note
   (e.g. for harmonic colour, passing chord, or modal mixture).
2. **Per-progression voice leading is strongly temperature-
   dependent.** VL ranges from 2.45 at T = 0.3 to 2.88 at T = 2.0,
   monotonically increasing with temperature. At T = 0.3 the model
   is *smoother than GT* (2.45 vs 2.82), while at T = 2.0 it is
   slightly *rougher* than GT.

CMF is approximately constant across T, so the practical benefit
of low T comes entirely from voice-leading smoothness — not from
melody fit. The recommended default sampling temperature for
end-users is therefore **T = 0.3**, the data-driven optimum of VL.

### 4.13 Statistical Analysis of the Transition Distribution

The §4.4 ablation result (Tonnetz +23.7 pp over Absolute under
free generation) is large but raises a methodological question:
is it a property of the *learned* distribution, or an artefact
of having only 1,403 model-generated transitions to count? We
investigate this with bootstrap confidence intervals and a
self-consistency baseline.

For each cell `(i, j)` of the 12 × 12 transition matrix, we
compute a 95 % bootstrap CI on the model's P(target | source)
estimate from 2,000 multinomial resamples of the model's 1,403
transitions. We then check whether each cell's GT value lies
inside the model's CI.

**Table 10: Bootstrap-95 % significance (130 test songs).**

| Baseline | JSD vs GT | Interpretation |
|:--|--:|:--|
| Uniform over all 144 cells | 1.873 | "zero skill" reference |
| GT vs random half of GT (self-consistency) | 0.023 ± 0.004 | same-distribution noise floor |
| **Model vs GT** | **2.172** | 95.7× the noise floor |

130 of 144 cells differ significantly by the bootstrap CI
criterion. **128 are under-uses** (the model places less
probability mass on them than GT does); **2 are over-uses**:
V → ii (G → D, 4.4 % → 27.3 %) and V → ♭III (G → E♭, 1.8 % →
9.0 %). The model is essentially as different from GT as a
uniform distribution would be — but the difference is *not*
randomness; it is concentrated on a small number of strongly
learned preferences. The bootstrap distributions for five
representative transitions are visualised in
`experiments/results/chord_transition_stats.png`.

### 4.14 Chord-Transition Heatmaps

We visualise the §4.4 ablation at the level of the full 12 × 12
transition matrix in Figure 2.

![Chord-transition heatmaps. Left: ground-truth P(target | source)
aggregated over 8 097 test songs, with 88 602 chord-event pairs
(after collapsing Hooktheory's split-held-chord entries).
Middle: model-generated matrix on 110 songs with 1 403
chord-event pairs (deduplicated). Right: log2 ratio of model
vs ground truth. The model's strongest learned preference is
V → ii (G → D, 4.4 % → 27.3 %); the only other statistically
significant over-use is V → ♭III (G → E♭, 1.8 % → 9.0 %).](experiments/results/chord_transitions.png)

*Figure 2: Chord-to-chord transition matrices for ground truth
(left) and model output (centre), with their log2 ratio (right).
Both diagonals are zero by construction (consecutive same-root
pairs are collapsed).*

The matrix exposes three concrete gaps in the model's learned
harmony that motivate §4.11's extended Tonnetz ablation:

- The model almost never uses the plagal cadence IV → I
  (37 % in GT vs 13 % in the model). This is the most-used
  "non-functional" cadence in pop music (the "Amen cadence");
  the model appears to have learned functional motion but
  under-uses this colour move.
- The model rarely uses modal-mixture transitions such as
  I → ♭VI (2.7 % vs 0 % in the model sample) or ♭VII → I (3.1 %
  vs 0 %). These moves are characteristic of rock and folk and
  require the model to reason about parallel-minor substitution.
- The model's only robust over-use is V → ii, the secondary
  dominant. The model gravitates to functional motion towards
  dominant-like targets (ii, ♭III, V) and rarely uses the
  "return-to-tonic" motions that characterise GT (V → I, IV → I).

### 4.15 Sampling-Temperature Sensitivity

The §4.3 free-generation accuracy result is reported at three
temperature settings. To map the broader temperature-accuracy
trade-off we sweep T ∈ {0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0} and
compute both (a) free-generation root ACC (§4.3) and (b) the
Jensen-Shannon divergence between the generated transition
matrix and the GT transition matrix (§4.14).

**Table 11: Temperature sweep (110 test songs).**

| T | Root ACC (free) | JSD vs GT |
|--:|--:|--:|
| 0.5 | 0.310 | 2.443 |
| 0.7 | 0.305 | 2.264 |
| 1.0 | 0.231 | 1.698 |
| 1.3 | 0.196 | 1.579 |
| 1.5 | 0.180 | 1.560 |
| 1.7 | 0.165 | 1.458 |
| 2.0 | 0.142 | 1.372 |

Free-generation root ACC decreases monotonically as T increases
(0.310 → 0.142 from T = 0.5 → 2.0). JSD vs GT decreases
monotonically in the opposite direction (2.443 → 1.372).
These two metrics move in *opposite directions* with T, in the
same way that voice leading (§4.12) moves opposite to JSD.
For end-user quality, low T wins; for aggregate transition
distribution match, high T wins. The recommended default
T = 0.3 (§4.12) sits in the high-accuracy, low-JSD end of this
trade-off. Figure 3 shows the temperature sweep heatmaps and
the JSD-vs-T curve.

![Temperature sweep heatmaps (top) and JSD-vs-T curve (bottom).
Each top panel shows P(target | source) for one temperature.
As T increases the matrices become flatter and the dominant
G → D column shrinks (69 % at T = 0.5 → 38 % at T = 1.7). The
JSD-vs-T curve is monotonically decreasing over the tested
range, in direct contrast to the voice-leading curve in
Figure 1.](experiments/results/chord_transition_temperature.png)

*Figure 3: Temperature sweep. The JSD-vs-T curve decreases
monotonically, while the voice-leading curve in Figure 1
increases monotonically — the two views of "model quality"
disagree about the optimal T.*

### 4.9 Cross-Dataset Validation [PLACEHOLDER]

**TODO before ISMIR submission**: Re-evaluate the trained
Tonnetz model on a second lead-sheet corpus to test
generalisation outside Hooktheory. Candidate datasets in
priority order:

1. **Wikifonia** — 4,689 lead sheets used by AutoHarmonizer
   [@wu_autoharmonizer_2023]; the same-domain vocabulary shift
   (more jazz / Latin) would stress-test the chord vocabulary.
2. **iReal Pro forum exports** — large but legally murky; cite
   the relevant community source if used.
3. **A stratified Hooktheory subset** (e.g., pre-2000 vs
   post-2010 songs; major-key only vs minor-key only) — if no
   external corpus is available, this still demonstrates that
   the model has not memorised dataset-specific quirks.

The protocol should mirror Section 4.3 and Section 4.4
(argmax, free generation, root-ACC relative to the test-set
tonic) and should report both the per-corpus number and the
delta against the Hooktheory number. The expected pattern: a
modest drop (1-5 pp) on Wikifonia due to vocabulary mismatch,
with the Tonnetz advantage over the absolute baseline
preserved.

**Expected Table 7 (placeholder)**:

| Corpus | Tonnetz Root ACC | Absolute Root ACC | Δ |
|:--|--:|--:|--:|
| Hooktheory (reference) | 0.3303 | 0.0933 | +0.2371 |
| [TODO: Wikifonia] | [TODO] | [TODO] | [TODO] |
| [TODO: subset] | [TODO] | [TODO] | [TODO] |

### 4.10 Human Listening Study [PLACEHOLDER]

**TODO before ISMIR submission**: A small forced-choice A/B
preference test (Tonnetz vs absolute baseline output, blind to
participants) would lift the paper above its current
fully-computational evaluation.

A reasonable scope:

- **N = 15-20 participants**: music students or amateur
  instrumentalists with at least intermediate theory knowledge
  (sight-reading + functional harmony basics).
- **Stimuli**: 8-10 melody excerpts (≈ 8 bars each) from the
  Hooktheory test set; for each melody, two harmonisations
  (Tonnetz, absolute) are generated at T=0.3; participants
  rate each on a 1-5 Likert scale ("musical naturalness",
  "voice leading", "fit with melody") and pick a forced-choice
  preference.
- **Analysis**: paired t-test on Likert scores; binomial test
  on preference counts; report Cohen's d.

We expect the Tonnetz output to win on voice leading and
musical naturalness (consistent with the voice-leading analysis
in Section 4.6) but to tie or lose on melody fit (since both
models see the same melody).

**Expected Figure 4 (placeholder)**: stacked bar chart of
preference counts (Tonnetz / Tie / Absolute) with 95 % CI.

### 4.11 Extended Tonnetz Ablation [PLACEHOLDER]

**TODO before ISMIR submission**: ablate the three Tonnetz
coordinates individually to quantify their individual
contributions.

Variants to train and evaluate:

- **F-only**: encode chords by F coordinate alone (vocab
  13). Tests whether cycle-of-fifths geometry alone is enough.
- **F + C**: encode chords by F and C without quality bucketing
  (vocab 65). Tests whether the (F, C) plane alone captures
  the harmonic function, with the quality bucket acting as
  decoration.
- **F + Q** (no C): tests whether the C-coordinate (the
  Neo-Riemannian R transformation) is doing meaningful work.
- **F + C + Q** (full): the reported Tonnetz model.

All variants should be trained with identical hyperparameters
and evaluated under free generation. We expect F+Q to perform
much worse than F+C+Q on minor-key progressions (because
parallel-minor / relative-minor substitutions rely on C), and
F-only to perform poorly across the board.

**Expected Table 8 (placeholder)**:

| Variant | Vocab | Root ACC (free gen) |
|:--|--:|--:|
| F only | 13 | [TODO] |
| F + C | 65 | [TODO] |
| F + Q | 208 | [TODO] |
| F + C + Q (full) | 1,040 | 0.3303 |

A 2D Tonnetz visualisation figure (the (F, C) plane with
predicted chord transitions plotted as arrows) would make the
ablation visually interpretable.

## 5. Discussion

### 5.1 Why the Free-Generation Gap Is So Large

The most striking result in our experiments is the 23-fold
amplification of the Tonnetz advantage between teacher forcing
and free generation (from +1.0 pp to +23.7 pp root accuracy).
We attribute this to the fundamental asymmetry of what the two
encodings require the model to learn.

Under absolute-pitch encoding, the same harmonic function — a I
chord, a V chord — maps to 12 different tokens depending on the
key. The model must either (a) learn 12 independent copies of
every harmonic pattern, or (b) infer the key from melody context
before selecting the appropriate pattern. Teacher forcing masks
this weakness by providing the correct chord history, which
implicitly signals the key. Free generation strips away this
crutch: the model must deduce the key from melody alone, and the
absolute encoding's 12-way ambiguity causes catastrophic
confusion.

Under Tonnetz encoding, the I chord is always the same token.
The model learns one harmonic grammar that transfers across all
keys. Key detection is still needed at decode time (to map
relative roots back to absolute pitches), but the model's
*internal* computation is completely key-agnostic.

### 5.2 Music as a Compact Language

Our second motivating hypothesis — that music requires smaller
models than natural language — finds partial support in our
results. The ~1 M parameter Chord-GPT achieves 94 %
teacher-forcing accuracy on a vocabulary of 1,040 chord types.
By comparison, GPT-2 (117 M parameters, >100× larger) achieves
~50 % top-1 accuracy on next-token prediction for natural
language with a 50,257-token vocabulary [@radford_gpt]. The
tasks are not directly comparable, but the order-of-magnitude
difference in model size for comparable perplexity is
suggestive.

The geometric constraints of the Tonnetz lattice may partially
explain this efficiency. In natural language, the word following
"the" could be almost any noun; the transition space is vast and
largely unstructured. In tonal harmony, the chord following a
V⁷ is overwhelmingly likely to be I (or vi as a deceptive
cadence) — the transition space is a small, structured
neighbourhood on a low-dimensional lattice. A small model can
memorise this neighbourhood; a large model would overfit.

### 5.3 Task-Grounded Evaluation Reveals a Concrete Bias

The §4.12 task-grounded evaluation reveals a concrete,
actionable finding that aggregate-distribution metrics alone
would miss: the model's *only* statistically significant
over-use is **V → ii** (G → D, 4.4 % → 27.3 %). All other
distributions away from GT are under-uses. This is not a
sampling artefact — bootstrap CIs at the 130-song sample size
are tight enough to distinguish genuine over-uses from noise
(§4.13). The model has learned functional motion toward
dominant-like targets (V → ii, V → ♭III) but rarely produces the
"return-to-tonic" motion that is the most common pattern in
pop (V → I, IV → I, ♭VII → I).

Practically, this means the model is best used as a **co-creative
suggestion engine** that proposes locally-plausible next chords
rather than as an autonomous harmoniser that closes cadences.
A second training pass that up-weights the plagal cadence
(IV → I) and the Mixolydian ♭VII → I cadence in the loss would
likely close this gap. We treat this as the most natural
follow-up to the present paper.

### 5.4 Two Temperature Regimes

The §4.12 and §4.15 analyses jointly establish that
**sampling temperature and the choice of evaluation metric are
deeply entangled**. Two views of "model quality" disagree about
the optimal T:

- Aggregate metrics (JSD vs GT transition distribution, §4.15)
  prefer high T because high-T sampling produces more diverse
  transitions that happen to match the spread of GT.
- Task-grounded metrics (per-progression voice leading, §4.12)
  prefer low T because low-T sampling stays close to the
  model's argmax, which is conditioned on the melody and
  therefore locally coherent.

We resolve this by recommending T = 0.3 as the user-facing
default. At T = 0.3 the model is smoother than GT (VL = 2.45
vs 2.82) and matches or beats GT on melody fit (CMF = 40.9 %
vs 34.4 %), without the random-walk behaviour that high-T
sampling introduces.

## 6. Limitations

We enumerate the limitations of this work explicitly.

1. **Single-dataset evaluation.** All quantitative results are
   on Hooktheory. Cross-dataset validation is reported as a
   placeholder in §4.9 and is required for camera-ready
   submission.

2. **No human evaluation.** All quality metrics are
   computational. The free-generation gap of +23.7 pp is
   impressive on numerical metrics but we have not verified
   that human listeners perceive the Tonnetz output as more
   musical. A listening study is a placeholder in §4.10.

3. **Chord progression only.** The model generates chord
   tokens; it does not generate accompaniment patterns, bass
   lines, voicing, or other arrangement elements. The 2-track
   MIDI output places one chord per half-bar — a coarse
   accompaniment template, not a full arrangement.

4. **Single key per song.** Mid-song modulations are not
   supported. Extending to modulation would require a
   key-change token (as in AutoHarmonizer's `<KEY_CHANGE>`
   marker).

5. **Quality bucketing.** The 16-category quality bucketing
   collapses rarer chord shapes (altered dominants, 7sus4,
   6/9, etc.) into an "other" bucket. Expanding to 25-30
   quality codes would improve coverage of jazz / fusion
   repertoire.

6. **Decoder-only architecture.** A dedicated melody encoder
   in an encoder-decoder design might improve melody
   utilisation, especially for longer sequences where the
   decoder's self-attention budget is split between melody
   recall and chord prediction.

7. **Range clamping.** Inference is bounded by the 13-fifth ×
   5-third × 16-quality lattice (F ∈ [−6, +6], C ∈ [−2, +2]).
   Extreme progressions (e.g., rapid chromatic root motion
   across more than 6 fifths) clamp to the lattice boundary.

8. **Modest absolute free-generation accuracy.** The Tonnetz
   model achieves 33 % root ACC under free generation —
   substantially better than the absolute baseline (9 %) but
   far from saturated. The model is best used as a
   co-creative suggestion engine rather than as an autonomous
   harmoniser.

9. **Concrete harmonic gaps revealed by §4.12 / §4.14.** The
   model over-uses V → ii and under-uses IV → I, ♭VII → I,
   and the modal-mixture moves I → ♭VI and I → ♭VII. We do not
   attempt to close these gaps in the present paper — they
   are signposted as concrete directions for the extended
   Tonnetz ablation (§4.11) and for future weight-shaping
   experiments (§5.3).

## 7. Conclusion

We presented Chord-GPT, a melody-to-chord harmoniser that uses
a novel Tonnetz-based chord tokenisation scheme within a
compact GPT-style Transformer. The key insight is that encoding
chords as discrete lattice coordinates — rather than chromatic
pitch classes or flat integer IDs — gives the model a
geometry-aware vocabulary where harmonic proximity equals
token proximity. This design choice produces a modest ~1 pp
advantage under teacher forcing but a dramatic **+23.7 pp**
advantage under free generation, demonstrating that the Tonnetz
encoding genuinely learns transposition-invariant harmonic
functions.

Going beyond the aggregate ablation result, the task-grounded
evaluation (§4.12) provides the user-relevant picture: the
generated progressions have chord-melody fit comparable to
human compositions and voice-leading smoothness *better* than
the ground truth at the recommended T = 0.3 sampling temperature.
The statistical analysis (§4.13) separates genuine learning from
sampling noise and reveals one concrete, robust over-use (V → ii)
alongside several under-uses (plagal cadence, Mixolydian ♭VII →
I) that motivate future work.

The complete system — MIDI input, key detection, chord
generation, and 2-track MIDI output — is released as
open-source software with **69 unit tests**, **21 reproducible
scripts** (9 evaluation + 12 visualisation and analysis), and
pre-trained checkpoints. We hope this work encourages further
exploration of music-theory-informed representations for neural
music generation.

## Ethics Statement

This work uses publicly available music data (the Hooktheory
chord-melody dataset, which is released under a non-commercial
research license) and produces no content that could raise
copyright concerns beyond the underlying dataset's own terms.
No human subjects were involved in the experiments reported
in Sections 4.2-4.8; the human listening study described in
§4.10 will require IRB approval or equivalent ethics review
before data collection, and the §4.10 placeholder will be
replaced with the approved protocol before that section's
experiments are conducted.

The work has no foreseeable dual-use concerns: the model
generates chord progressions from melodies, a task with
established creative-tool precedent (e.g., Band-in-a-Box,
Impro-Visor). The model is not used to make decisions about
people, and the chord progressions it generates are not
intended to be evaluated as "good" or "bad" music in any
normative sense.

## Data & Code Availability

- **Code**: this paper accompanies an open-source Python
  implementation released under the MIT license at
  `https://github.com/AMagicPear/Chord-GPT`.
- **Data**: the Hooktheory chord-melody dataset is publicly
  available at `https://github.com/chrisdonahue/sheetsage`
  under the Hooktheory research-data terms of use.
- **Pre-trained checkpoints**: released via Git LFS in the
  repository, and as a Zenodo deposit (DOI: [TODO: add DOI])
  for permanent archiving.
- **Reproducibility**: **21 scripts** under `experiments/scripts/`
  re-derive every table and figure in this paper from the released
  checkpoints: the 9 core evaluation scripts (`01–09`) re-derive
  the tables, and the 12 visualisation / analysis scripts
  (`10–21`) re-derive the figures. All random seeds are fixed.

## Acknowledgements

We thank the Hooktheory team for making their chord-melody
dataset publicly available, the creators of Karpathy's minGPT
for the reference Transformer implementation, and the musicpy
project for chord-interval utilities. We also thank the ISMIR
reviewers for their feedback.

A software description of this system is [TODO: in review at /
accepted at] the Journal of Open Source Software [@joss_software].

## References

<!--
Render with: pandoc --cite --bibliography=paper.bib paper-ismir.md -o paper-ismir.pdf
The 19 entries from paper.bib should be formatted in the ISMIR
template's citation style (likely ACM SIGCONF or a custom
variant; check ISMIR 2027 template when published).
-->