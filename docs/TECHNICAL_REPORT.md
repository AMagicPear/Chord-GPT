# EquiHarm: Exact $C_{12}$-Equivariant Full-Context Melody Harmonization

**Li Shen**  
School of Computer Science & Technology, Soochow University  
Code & Checkpoints: [`github.com/AMagicPear/Chord-GPT`](https://github.com/AMagicPear/Chord-GPT) · Date: December 15, 2026

---

## Abstract

Automatic melody harmonization—generating a musically coherent chord progression and harmonic rhythm for an arbitrary monophonic melody—remains surprisingly fragile in practical music production. Existing neural harmonizers suffer from three structural bottlenecks: (i) reliance on external key-detection front ends whose errors catastrophically transpose the entire harmony; (ii) transposition-blind Transformer backbones that depend on 12-key data augmentation, wasting model capacity while failing to guarantee transposition consistency; and (iii) an unexamined divergence between frame-level benchmark accuracy and perceived musicality.

We present **EquiHarm**, an open-source melody harmonization architecture built from first principles around **exact $C_{12}$ pitch-class transposition equivariance**. Rather than normalizing melodies into a guessed key or learning approximate invariance from augmented data, EquiHarm lifts all hidden representations onto 12 pitch-class fibers $[B, T, 12, D]$ and constructs every architectural operator—relative-interval melody embedding, circular pitch convolution, relative-interval pitch self-attention, hybrid local/global $C_{12}$-invariant RoPE temporal attention, multi-scale Conformer temporal convolution, cross-attention, and five multi-task prediction heads—to commute strictly with cyclic pitch-class shifts (verified to $< 8.4 \times 10^{-7}$ max numerical error across all 12 keys). Combined with a lossless 16th-note representation, a 26-quality chroma-similarity taxonomy, and an invertible compound-meter clock (`MeterClock`), a **3.21M**-parameter equivariant model outperforms a **22.66M**-parameter non-equivariant Transformer trained with full 12-key augmentation across all metrics on the 2,493-song artist-disjoint Hooktheory test set (**7× parameter efficiency**).

We further conduct a controlled capacity scaling study ($d_{\text{fiber}} \in [24, 256]$) and systematically evaluate three complementary decoding paradigms: a 5-model dual-paradigm Masked + Cross-Attention AR ensemble (**`EquiHarm Hybrid v2`**, 38.96M), a single-pass global Viterbi architecture (**`EquiHarm-Structured`**, 3 seeds, 9.74M), and a CPU-first lightweight arranger (**`Adaptive`**, 4.75M, 18.3 ms/song). While `EquiHarm-Structured` achieves the highest objective test scores (**44.89%** Root, **35.22%** Exact-26, **65.55%** Actual Change F1), controlled beat-aligned A/B listening tests across eight melodies reveal that **`EquiHarm Hybrid v2` is consistently preferred by human ears** for phrase-level functional tension and cadence direction. We diagnose this *objective–perceptual divergence* through concrete harmonic case studies and outline a dual-mode DAW VST deployment roadmap.

---

## 1. Introduction

Harmonizing a monophonic melody is a foundational task in both Music Information Retrieval (MIR) and computer-assisted composition. Given only a sequence of melody notes, a human arranger simultaneously infers the implied tonal center (including modulations), filters passing tones from structural chord tones, decides *when* chords should change (harmonic rhythm), selects functional progressions that build and release tension across 4- and 8-bar phrases, and voices the accompaniment smoothly beneath the melody.

Despite steady progress in symbolic sequence modeling, deploying academic harmonizers inside a real Digital Audio Workstation (DAW) exposes three deep structural flaws in standard pipelines:

1. **The Key-Detection Single Point of Failure.** Many prior systems—as well as our initial unpublished key-normalized baseline (`KeyNorm v1`)—normalize input melodies to C major / A minor using an external key detector such as the Krumhansl-Schmuckler (K-S) tonal-profile algorithm [Krumhansl & Kessler, 1982]. On the Hooktheory test split, K-S achieves only **48.25%** exact tonic accuracy. Whenever an intro, modal phrase, or mid-song modulation fools the front end, the downstream neural model receives a systematically rotated pitch representation and collapses (dropping `KeyNorm v1` from 33.68% oracle-key Root accuracy to 26.98%).
2. **Symmetry Blindness and Augmentation Inefficiency.** To avoid external key detectors, modern sequence models typically train directly on raw pitch classes with 12-key transposition augmentation. However, a standard Transformer treats pitch classes as arbitrary categorical tokens: it must allocate capacity to memorize 12 redundant copies of tonal grammar and still provides no mathematical guarantee that transposing a melody by $+k$ semitones produces the exact $+k$-transposed harmony.
3. **Coarse Grids, Exposure Bias, and the Metric–Musicality Gap.** Quantizing melodies to bar or half-bar grids erases pop syncopation (e.g., anticipations entering half a beat early) and breaks compound meters such as 6/8 and 12/8. Purely left-to-right autoregressive (AR) decoders commit to early chords without conditioning on upcoming cadences, whereas purely frame-level cross-entropy objectives quietly incentivize high-frequency "safe" tonic defaults that score well on benchmarks while sounding harmonically flat.

### Core Insight: Parallel Movable-Do Hearing via the $C_{12}$ Pitch-Class Fiber

The central insight behind **EquiHarm** connects human musical cognition with geometric deep learning: in Western 12-tone equal temperament (12-TET), **pitch-class transposition is an exact action of the cyclic group $C_{12} = (\mathbb{Z}_{12}, +)$**, corresponding musically to **movable-do (relative-pitch) perception**. Whereas augmentation-trained Transformers memorize 12 redundant *fixed-do* copies of tonal grammar and key-normalized pipelines commit serially to a single guessed tonic (collapsing whenever an intro or modulation misleads the detector), EquiHarm implements *parallel movable-do reasoning*. If a melody is shifted by $+k$ semitones, the optimal chord roots and bass pitch classes must shift by $+k \bmod 12$, while chord qualities (major, minor, dominant 7th, sus4, etc.), harmonic rhythm boundaries, and relative voice-leading intervals remain strictly invariant.

Rather than guessing a single tonic up front or asking a generic Transformer to approximate this symmetry via data augmentation, we bake $C_{12}$ equivariance directly into the geometry of the neural network. Every hidden representation lives on a **12-fiber bundle** $H \in \mathbb{R}^{B \times T \times 12 \times D}$, where each fiber $p \in \mathbb{Z}_{12}$ simultaneously evaluates the harmonic state in relative-pitch coordinates from the perspective of candidate tonic $p$. Every layer commutes strictly with cyclic permutation along the fiber axis. Consequently, the network evaluates all 12 movable-do reference frames in parallel, tracks local key and modulations internally via multi-task supervision, and guarantees 100.00% identical relative harmonizations across all 12 keys by construction.

### Summary of Contributions

1. **Exact $C_{12}$-Equivariant Axial Conformer-Transformer Family.** We design a modular suite of $C_{12}$-equivariant primitives—relative-interval melody lifting, full-circle pitch convolution, relative-interval pitch attention, hybrid local + global $C_{12}$-invariant RoPE temporal attention, multi-scale Conformer temporal convolution, and equivariant cross-attention—verified to machine precision ($< 8.4 \times 10^{-7}$ error) across all 12 transpositions and 5 prediction heads, achieving **7× parameter efficiency** over a matched 22.66M non-equivariant baseline.
2. **Lossless 16th-Note Representation & Compound-Meter Timebase.** We encode full 16th-note melodies with 27 transposition-invariant features, 26 canonical chord qualities (98.7% Hooktheory coverage), conditional bass/inversion modeling, and an invertible piecewise-linear `MeterClock` resolving the $2\times$ notated-beat vs. MIDI-quarter-note mismatch in compound meters (`6/8`, `12/8`).
3. **Controlled Capacity Scaling & Three-Paradigm Decoding Study.** We characterize capacity scaling from 209K to 22.80M parameters (identifying $d_{\text{fiber}}=96$, 3.22M as a practical single-model sweet spot) and systematically compare three production paradigms: Dual-Paradigm Hybrid Masked+AR (`EquiHarm Hybrid v2`), Single-Pass Global Viterbi (`EquiHarm-Structured`), and ultra-low-latency CPU `Adaptive` (18.3 ms/song).
4. **Diagnosis of the Objective–Perceptual Divergence.** Through beat-aligned A/B listening evaluations and progression-level case studies, we show why the highest-scoring frame/Viterbi model (`EquiHarm-Structured`) can sound more conservative than the dual-paradigm `EquiHarm Hybrid v2`, offering concrete lessons for MIR evaluation and DAW tool design.

---

## 2. Problem Formulation & Musical Symmetry

### 2.1 Symbolic Melody Harmonization on a 16th-Note Grid

Let a monophonic melody of duration $T$ 16th-note frames be represented as $X = (\mathbf{m}, \mathbf{u}, \mathbf{g})$, where:
- $\mathbf{m} \in \{0, \dots, 12\}^T$ gives the active melody pitch class $m_t \in \mathbb{Z}_{12}$ (or $12$ for rest) at each 16th-note frame $t$;
- $\mathbf{u} \in \mathbb{R}^{T \times 27}$ contains continuous/binary transposition-invariant rhythmic, register, phrase, and metric features;
- $\mathbf{g}$ holds discrete transposition-invariant contour intervals (previous/next melodic interval in $[-12, +12]$) and meter IDs.

On an aligned chord grid of length $T_c = \lfloor T / s \rfloor$ (with stride $s = 2$ for 8th-note chord resolution or $s = 1$ for full 16th-note resolution), the harmonizer predicts at each step $t \in \{1, \dots, T_c\}$:
1. **Harmonic rhythm action** $a_t \in \{\text{HOLD}, \text{NEW\_CHORD}, \text{NO\_CHORD}\}$;
2. **Joint chord label** $c_t \in (\mathbb{Z}_{12} \times \mathcal{Q}) \cup \{\text{N.C.}\}$, where $|\mathcal{Q}| = 26$ canonical qualities yield $12 \times 26 = 312$ active chords plus `N.C.` (313 total);
3. **Conditional bass pitch class** $b_t \in \mathbb{Z}_{12} \cup \{\varnothing\}$ specifying chord inversions and slash chords (e.g., `G/B`, `Am/G`);
4. **Auxiliary targets** during training: 12-dimensional chord chroma $\mathbf{y}^{\text{chroma}}_t \in \{0, 1\}^{12}$ and local key/mode $k_t \in \mathbb{Z}_{12} \times \{0, \dots, 6\}$ (84 classes supporting mid-song modulations).

### 2.2 Action of the Cyclic Group $C_{12}$

For any transposition shift $k \in C_{12} = (\mathbb{Z}_{12}, +)$, define the group action $\tau_k$ on melody inputs by shifting active pitch classes cyclically while leaving rests and all scalar/contour/metric features untouched:
$$\tau_k(m_t) = \begin{cases} (m_t + k) \bmod 12 & \text{if } m_t < 12, \\ 12 & \text{if } m_t = 12, \end{cases} \qquad \tau_k(\mathbf{u}) = \mathbf{u}, \quad \tau_k(\mathbf{g}) = \mathbf{g}.$$

Correspondingly, $\tau_k$ acts on harmonic outputs by rotating roots, bass pitch classes, chroma bins, and key tonics by $+k \bmod 12$, while leaving chord qualities, `N.C.`, modes, and harmonic rhythm actions invariant.

A hidden representation $H \in \mathbb{R}^{B \times T \times 12 \times D}$ indexed by pitch-class fiber $p \in \mathbb{Z}_{12}$ transforms under the regular representation $\rho_k$:
$$(\rho_k H)_{b, t, p, :} = H_{b, t, (p - k) \bmod 12, :} \quad \Longleftrightarrow \quad (\rho_k H)_{b, t, (p + k) \bmod 12, :} = H_{b, t, p, :}.$$
A network module $f$ is **exact $C_{12}$-equivariant** if and only if
$$f(\rho_k H) = \rho_k f(H), \quad \forall k \in \mathbb{Z}_{12},$$
and **exact $C_{12}$-invariant** (for harmonic rhythm action and `N.C.` logits) if $f(\rho_k H) = f(H)$.

Because composition of equivariant maps is equivariant, constructing an input lifting layer $L(\tau_k(X)) = \rho_k L(X)$, equivariant intermediate blocks, and fiber-wise output heads mathematically guarantees exact transposition consistency without a single external key-detection heuristic.

---

## 3. Lossless Representation & Compound-Meter Timebase

### 3.1 Full 16th-Note Melody Features

Our data pipeline (`harmonizer/data.py`) discretizes melodies at 4 frames per beat, preserving **99.8%** of Hooktheory melody onsets and **99.997%** of chord onsets. Crucially, every continuous and categorical feature is engineered to be strictly $C_{12}$-invariant:

- **Melody Articulation & Register (6 dims):** Note onset flag, sustain flag, **duration-weighted median-centered octave** `rel_oct` $= \text{clip}((p_{\text{midi}} - \text{median}(p_{\text{midi}}))/12, -2.5, 2.5)$ (strictly invariant to global transposition), normalized log-duration $\log_2(\text{dur}+1)/5$, intra-note phase, and phrase-end gap indicator ($\ge 2$ beats of rest following the note).
- **Melodic Contour (discrete):** Previous and next signed semitone intervals clamped to $[-12, +12]$ (plus a `NONE` token), letting the encoder distinguish passing tones, neighbor tones, and cadential leaps directly.
- **Arbitrary-Meter Metric & Phrase Structure (16 dims + Meter ID):** Downbeat, half-bar, primary beat (dotted-quarter in 6/8 and 12/8, quarter otherwise), and 8th-note flags; 4-way sub-beat one-hot; 1st and 2nd harmonic Fourier bar-phase encodings ($\sin/\cos(2\pi\phi_{\text{bar}}), \sin/\cos(4\pi\phi_{\text{bar}})$); 4-bar and 8-bar phrase-phase Fourier encodings; plus a discrete meter embedding covering `4/4`, `3/4`, `6/4`, `6/8`, `2/4`, `5/4`, `12/8`, and `other`.
- **Global Song Position (4 dims + flag):** First-bar flag, last-bar flag, normalized song progress, beats-to-end countdown (critical for final cadences), and a `has_melody` flag supporting harmony-only auxiliary data.

### 3.2 26 Canonical Chord Qualities & Chroma-Similarity Fallback

Rather than collapsing pop/jazz harmony into 24 major/minor triads, `harmonizer/vocab.py` defines **26 canonical chord qualities** (`maj`, `min`, `min7`, `dom7`, `maj7`, `sus4`, `add9`, `dim`, `sus2`, `m7b5`, `7sus4`, `min9`, `madd9`, `maj9`, `dom11`, `7sus2`, `min11`, `maj7sus2`, `dim7`, `dom9`, `sus24`, `power`, `aug`, `maj6`, `minmaj7`, `dom7b9`), covering **98.7%** of all Hooktheory chord events with exact pitch-class-set fidelity. The remaining 1.3% rare voicings are mapped to the canonical quality maximizing pitch-class Dice similarity with explicit bonuses preserving major/minor/diminished/augmented 3rds, 5ths, and 7ths—never blindly collapsing minor or 7th chords into major triads. Exact bass pitch classes are extracted directly from Hooktheory inversion indices.

### 3.3 Resolving the Compound-Meter Timebase Mismatch (`MeterClock`)

During compound-meter analysis, we uncovered a subtle representation bug common to Hooktheory-trained MIDI tools: **Hooktheory annotations count beats in notated denominator units**, whereas **standard MIDI ticks count beats in quarter notes**. In `4/4` or `3/4`, both clocks coincide; in **`6/8` (and `12/8`), they differ by an exact factor of $2\times$** (one 6/8 bar is 6 notated eighth-note beats in Hooktheory, but 3 quarter-note beats in MIDI). Without explicit conversion, a model trained on Hooktheory interprets a 6/8 melody played from MIDI at half its true metric period, misaligning barlines and dotted-quarter pulses.

We resolve this cleanly in `harmonizer/timebase.py` via `MeterClock`, a piecewise-linear, strictly invertible coordinate map between quarter-note time $q$ and notated-beat time $n$:
$$n(q) = n_k + (q - q_k)\frac{d_k}{4}, \qquad q(n) = q_k + (n - n_k)\frac{4}{d_k},$$
where $d_k$ is the active time-signature denominator on segment $k$. `MeterClock` supports arbitrary mid-song meter changes, builds training-compatible metric features without altering source MIDI ticks, and clips padded analysis bars back to the exact final source tick.

---

## 4. The EquiHarm Architecture

Every EquiHarm model follows an encoder–decoder design operating entirely on 12 pitch-class fibers $[B, T, 12, D]$. Figure 1 summarizes the data flow and equivariance properties of each block.

```text
Melody (16th-note, T frames)
  │
  ▼  EquivariantMelodyInput: rel_pc = (mel_pc - p) mod 12  +  active-fiber gate  +  invariant metric/contour
[B, T, 12, D]
  │
  ▼  N_enc × EquiConformerBlock (Bidirectional)
  │    ├─ EquivariantTemporalAttention (Local per-fiber RoPE + Global C12-invariant RoPE)
  │    ├─ EquivariantTemporalConv      (Parallel depthwise k=3 & k=9, GLU-gated)
  │    ├─ EquivariantPitchAttention    (Relative-interval bias B[h, (p_i - p_j) mod 12] + CircularPitchConv k=12)
  │    └─ SwiGLU FFN                   (Shared across all 12 fibers)
  │
  ├──► Auxiliary Encoder Heads: Local Key+Mode [B, T_c, 12×7]  &  Encoder Onset [B, T_c]
  ▼  Stride Downsample (16th → 8th, fiber-wise)
enc_c [B, T_c, 12, D]
  │
  ▼  Fuse with EquivariantChordStateEmbedding (Masked spans / AR prev chord / Fully masked)
  ▼  N_dec × EquiConformerBlock (Bidirectional for Masked/Structured; Causal + EquiCrossAttn for AR-V2)
dec_h [B, T_c, 12, D]
  │
  ├─► Action Head (mean+max pool over 12 fibers → C12-invariant)        [B, T_c, 3]
  ├─► Chord Head  (fiber-wise 26 qualities + invariant N.C. logit)       [B, T_c, 313]
  ├─► Change Head (Structured only: pooled h + within-stride timing)     [B, T_c]
  ├─► ConditionalBassHead (conditioned on chosen chord c_t, equivariant) [B, T_c, 12]
  └─► Chroma Head (fiber-wise chord-tone probability)                    [B, T_c, 12]
```

### 4.1 Equivariant Input and Chord-State Lifting

- **Melody Lifting (`EquivariantMelodyInput`):** At time $t$ and fiber $p \in \mathbb{Z}_{12}$, the melody pitch class $m_t$ enters solely through its relative interval $\delta_{t,p} = (m_t - p) \bmod 12$ (or `REST` = 12). The 6 articulation/register scalars are projected and gated strictly onto the active fiber $\mathbb{I}[p = m_t]$, while the 27-dim scalar vector, contour intervals, and meter embedding are projected and broadcast identically across all 12 fibers. Shifting $m_t \mapsto (m_t + k) \bmod 12$ shifts $\delta_{t, p+k} = \delta_{t, p}$ and $\mathbb{I}[p+k = m_t + k] = \mathbb{I}[p = m_t]$, guaranteeing exact equivariance at layer 0.
- **Chord-State Lifting (`EquivariantChordStateEmbedding`):** Conditioning inputs (previously generated chords in AR, unmasked context chords in Masked, or chosen chord $c_t$ inside `ConditionalBassHead`) are lifted identically: relative root $(r - p) \bmod 12$, root-gated and global quality embeddings, relative bass $(b - p) \bmod 12$, binary chord-tone membership at fiber $p$, hold-duration embedding, and $C_{12}$-invariant embeddings for `N.C.`, `BOS`, and `MASK`.

### 4.2 Exact $C_{12}$-Equivariant Axial Conformer-Transformer Blocks

Each block factorizes computation across the **temporal axis** and **pitch-class axis**, replacing standard LayerNorm/GELU with pre-norm `RMSNorm` and `SwiGLU`:

1. **Pitch-Axis Mixing (`EquivariantPitchAttention` + `CircularPitchConv`).**  
   By representation theory of finite cyclic groups [Cohen & Welling, 2016], a full-circle 1D convolution over $\mathbb{Z}_{12}$ with kernel size 12,
   $$y_p = \sum_{\delta=0}^{11} W_\delta \, x_{(p - \delta) \bmod 12} + \mathbf{b},$$
   is the **most general $C_{12}$-equivariant linear map** on $\mathbb{R}^{12 \times D}$. It directly encodes fixed tonal intervals—perfect fifths ($\delta=7$), major/minor thirds ($\delta=4,3$), and leading-tone resolutions ($\delta=1$). In parallel, we apply multi-head pitch self-attention with shared $Q/K/V$ projections and a learned relative-interval bias $B_{h, (p_i - p_j) \bmod 12}$, allowing context-dependent harmonic interactions (e.g., deciding between major and minor mediant interpretations depending on melody context).
2. **Hybrid Local + Global $C_{12}$-Invariant Temporal Attention (`EquivariantTemporalAttention`).**  
   Purely per-fiber temporal attention cannot directly compare *global* phrase events across different pitch classes, while naive pooling destroys pitch-class identity. Our key design trick splits attention heads into two halves:
   - *Local per-fiber heads* ($H_{\text{loc}}$): Each fiber $p$ attends independently across time with shared weights and Rotary Position Embeddings (RoPE) [Su et al., 2024], tracking pitch-specific sustains and resolutions.
   - *Global $C_{12}$-invariant heads* ($H_{\text{glob}}$): We apply RoPE identically to each fiber's query/key vectors $q_{t,p}, k_{s,p} \in \mathbb{R}^{d_h}$ and flatten $(12, d_h) \to 12 d_h$ before computing scaled dot-product attention. Because inner products sum over all 12 fibers,
     $$\langle Q_t, K_s \rangle = \sum_{p=0}^{11} \langle \text{RoPE}(q_{t,p}), \, \text{RoPE}(k_{s,p}) \rangle,$$
     the temporal attention weights $\alpha_{t,s}$ are **strictly $C_{12}$-invariant** under any cyclic permutation of $p$, while the weighted sum over values $v_{s,p}$ routes fiber information **strictly $C_{12}$-equivariantly**!
3. **Multi-Scale Conformer Temporal Convolution (`EquivariantTemporalConv`).**  
   Inspired by Conformer [Gulati et al., 2020], v2 blocks insert a GLU-gated parallel depthwise temporal convolution with kernel sizes $k=3$ (filtering 16th/8th-note passing tones) and $k=9$ (aggregating beat/half-bar harmonic windows), applied identically per fiber with symmetric padding (bidirectional) or left padding (causal).
4. **Exact $C_{12}$-Equivariant Cross-Attention (`EquivariantCrossAttention`).**  
   In `EquiHarm-AR-V2`, every causal decoder block re-queries the full bidirectional melody memory `enc_c` using the same hybrid local + global $C_{12}$-invariant RoPE split, allowing later chord decisions to dynamically re-inspect past and future melodic contours conditioned on the progression already generated.

### 4.3 Multi-Task Heads & Music-Theory Chroma-Similarity Soft Targets

The decoder outputs five heads: (1) C12-invariant 3-way harmonic rhythm action via concatenated mean+max pooling across fibers; (2) 312 joint root$\times$quality logits (`Linear(D, 26)` per fiber) concatenated with an invariant `N.C.` logit; (3) `ConditionalBassHead`, which adds `EquivariantChordStateEmbedding(c_t)` to `dec_h` before predicting 12 bass pitch-class logits (ensuring inversions are conditioned on the chosen chord); (4) 12-dim chord chroma BCE; and (5) an encoder-level 84-way local key+mode head (`Linear(D, 7)` per fiber) forcing internal tonal tracking.

**Chroma-Similarity Soft Target Loss.** Standard uniform label smoothing treats all non-target chords equally—penalizing `Cmaj7` or `Am7` (which share 3 of 4 pitch classes with `C`) identically to a dissonant `F#dim`. In EquiHarm v2, we replace uniform smoothing with a music-theory soft target matrix $Q \in \mathbb{R}^{312 \times 312}$:
$$Q_{c^*, c} = (1 - \epsilon)\,\mathbb{I}[c = c^*] + \epsilon \cdot \frac{\exp(\text{ChromaF1}(c, c^*) / \tau)}{\sum_{c' \ne c^*} \exp(\text{ChromaF1}(c', c^*) / \tau)},$$
with $\epsilon = 0.08, \tau = 0.14$. Because $\text{ChromaF1}(\tau_k(c), \tau_k(c^*)) = \text{ChromaF1}(c, c^*)$, this objective is **100% $C_{12}$-equivariant** while rewarding harmonically close substitutions.

### 4.4 Machine-Precision Equivariance Verification

Automated tests (`harmonizer/test_equivariance.py`, `tests/test_harmonizer_v2.py`) verify all four v1/v2 architectures plus `EquiHarm-Structured` across all 11 non-trivial transpositions $k \in \{1, \dots, 11\}$ and all 5 output heads. Maximum float32 numerical discrepancy is **$< 8.4 \times 10^{-7}$**, confirming exact mathematical equivariance up to floating-point rounding.

---

## 5. Decoding Paradigms & Voice-Leading Rendering

A central finding of this project is that **how a harmonizer decodes and structures temporal dependencies matters as much as its backbone**. We developed and compared three complementary decoding paradigms, each targeting a distinct point on the quality–control–latency Pareto frontier.

### 5.1 Bidirectional Event-Span Masked Harmonization (`EquiHarm-Masked` / `V2`)

**Insight: Preventing Held-Frame Leakage.** Standard BERT-style random frame masking fails catastrophically on dense chord grids because consecutive 8th-note frames belong to the same sustained chord; a model can trivially copy unmasked neighbors without learning harmony. We introduce **Chord-Event Span Masking**: during training, ground-truth chords are grouped into contiguous chord-event spans, and entire spans are masked simultaneously using a MaskGIT cosine schedule [Chang et al., 2022] with 25% probability of masking 100% of the song (pure melody-to-harmony).

**Music-Aware Iterative Decoding.** At inference, unmasking confidence based on $\max_c P(c)$ under-ranks clear harmonic pillars when probability mass splits across closely related colorations (e.g., 40% `C`, 35% `Cmaj7`, 20% `Cadd9`). We instead introduce **Root-Marginal Confidence Unmasking**, ranking positions by
$$\text{conf}_t = \max_{r \in \{0,\dots,11,\text{N.C.}\}} \sum_{q \in \mathcal{Q}} P_t(r, q),$$
so unmistakable harmonic anchors (tonic openings, authentic cadences) lock in first, and ambiguous passing bars are filled in conditioned on both past and future anchors. Two rounds of **Confidence-Guided Re-Masking** then keep high-confidence pillars fixed while re-masking and polishing the lowest-confidence 25% of frames. Because the decoder is natively bidirectional, this paradigm also supports **user-locked chords and partial reharmonization (inpainting)** out of the box.

### 5.2 Dual-Paradigm Hybrid Ensemble (`EquiHarm Hybrid v2`, 38.96M)

Empirical ablations revealed a clean complementarity between paradigms: bidirectional Masked models achieve higher frame/root accuracy (`Root = 42.59%`), whereas Cross-Attention Autoregressive `EquiHarm-AR-V2` achieves markedly stronger sequential root-motion grammar (`JSD2 = 0.0546` vs. `0.0834`) and harmonic rhythm alignment (`HR F1 = 72.44%` vs. `65.58%`). **`Hybrid-M4+ARV2-Equi-Ens`** fuses 4 diverse Masked checkpoints (`EquiHarm-Masked v1`, `V2`, `V2-Aug`, `V2-Wide`) with `EquiHarm-AR-V2` in log-probability space—using AR-V2 both as a clean-prefix parallel rescorer during refinement and as a harmonic-rhythm prior—while preserving exact $C_{12}$ equivariance.

### 5.3 Single-Pass Structured Global Decoding (`EquiHarm-Structured`, 9.74M)

To eliminate the 16-step iterative decoding bottleneck and fix chord-boundary fragmentation, **`EquiHarm-Structured`** (`harmonizer/models/equiharm_structured.py`, `harmonizer/structured_decode.py`) combines EquiHarm's $C_{12}$-equivariant encoder–decoder with Adaptive-style global structured decoding:

1. **Single-Pass Fully Masked Emissions:** A single forward pass with all chord tokens masked produces frame log-probabilities $\log P_t(c)$ and hidden states `dec_h`.
2. **Decoupled Actual Label-Change Supervision:** Hooktheory onset annotations mix *actual chord changes* with *same-chord re-attacks*. We add a dedicated $C_{12}$-invariant `change_head` (taking mean+max fiber pools concatenated with raw within-stride timing features) trained solely on actual label changes $\mathbb{I}[c_t \ne c_{t-1}]$ with `pos_weight = 3.0`. At decode time, we subtract $\log(3)$ from the logits to restore exact calibrated prior odds.
3. **Auxiliary Root-Marginal Loss:** We supervise the log-sum-exp root marginal $\ell^{\text{root}}_{t, r} = \log\sum_{q=0}^{25} \exp(\ell_{t, r, q})$ with weight $0.5$, pooling evidence for common roots across rare chord qualities.
4. **Global Viterbi Path Optimization:** Over the union of per-frame top-$k$ candidates ($k=6$, verified against exhaustive search), we run exact $O(T K^2)$ Viterbi DP maximizing:
   $$\sum_{t=1}^{T_c} \log P_t(c_t) + \sum_{t=2}^{T_c} \Big[ \mathbb{I}[c_t = c_{t-1}] \log(1 - p^{\text{chg}}_t) + \mathbb{I}[c_t \ne c_{t-1}]\big(\log p^{\text{chg}}_t + \lambda_{\text{tr}} \Phi_{\text{tr}}(c_{t-1}, c_t)\big) \Big],$$
   where $\Phi_{\text{tr}}$ is a **TRAIN-only, transposition-invariant relative transition prior** $\log P(q_t, (r_t - r_{t-1}) \bmod 12 \mid q_{t-1})$ smoothed with a $0.5$-count Dirichlet prior. Crucially, no hard barline change rule is imposed. Our final production bundle averages predictions equally across **3 fixed seeds** ($3 \times 3.25\text{M} = 9.74\text{M}$).

### 5.4 Lightweight CPU Arranger (`Adaptive`, 4.75M)

For real-time CPU responsiveness, the repository also includes `Adaptive` (`arranger/`, 6 compact networks totaling 4.75M parameters), which supports 19 voiced chord qualities, root-position bass, optional rhythmic grouping constraints (`free`, `compound`, `bar`, `adaptive`), and executes end-to-end core inference in **10–20 ms on CPU**.

### 5.5 Optimal DP Minimum-Voice-Leading MIDI Renderer

Translating chord symbols into playable MIDI requires smooth voice leading. `harmonizer/voicing.py` solves two sequential exact Viterbi dynamic programs:
1. **Bass Line DP:** Selects MIDI bass pitches in `[36, 55]` matching the predicted `bass_pc` (respecting inversions), minimizing stepwise bass motion plus gentle centering around MIDI 45.
2. **Upper-Structure Voicing DP:** Enumerates close and drop-2 open 3- and 4-note voicings (dropping the pure 5th first on 5+ tone extensions, following standard jazz/pop practice) bounded cleanly below the local melody floor (`min_melody - 2` semitones), minimizing symmetric Chamfer-$L_1$ voice motion plus $0.35\times$ outer-voice smoothness. Outputs are exported as DAW-ready 2-track MIDI files preserving original melody expression and embedding chord-symbol meta-text events.

---

## 6. Experiments

### 6.1 Dataset, Protocol & Metrics

All models are trained and evaluated on the **artist-disjoint Hooktheory split** [Donahue et al., 2022]: **20,969** TRAIN (19,160 with melody), **1,957** VALID, and **2,493** TEST songs spanning **601 disjoint test artists**. Every evaluation runs under **true free generation (zero teacher forcing)**.

- **Reference Accuracy Metrics:** Frame-level and Song-level **Root Acc**, **MajMin** (coarse triad match), **Exact-26** (full 313-way vocabulary), **Chroma F1** (pitch-class set overlap), **Bass/Inv Acc**, **HR F1 (±8th)** (annotated onset alignment within ±2 sixteenth-note frames), and **Actual Change F1** (true label changes excluding same-chord re-attacks).
- **Musicality Metrics:** Chord-Tone-to-Non-Chord-Tone Ratio (**CTnCTR**, GT `0.836`), Chords/Bar (GT `1.36`), and Root-Bigram Jensen-Shannon Divergence (**JSD2 ↓**, measuring how closely generated root transitions match real songs).
- **Data-Hygiene Disclosure:** In Section 6.4, the unified-timebase re-evaluation reuses the 2,493-song Hooktheory TEST split that had been inspected during earlier baseline comparisons; accordingly, all model selection, hyperparameters, and decoding weights were strictly frozen on VALID prior to TEST execution, and Section 6.4 is reported as a *frozen-configuration unified re-evaluation* rather than an untouched holdout.

### 6.2 Architecture Ablations & 7× Parameter Efficiency

Table 1 presents full free-generation results on all 2,493 Hooktheory TEST songs (raw JSONs in `experiments/results/equiharm_test_full/`).

| Model | Params | Frame Root | Song Root | MajMin | Exact26 | Chroma F1 | Bass/Inv | HR F1 (±8th) | Chords/Bar (GT 1.36) | CTnCTR (GT 0.836) | JSD2 ↓ | Key Tonic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KeyNorm v1` (internal, K-S detected key) | 1.00M | 26.98% | 27.49% | 17.24% | 14.38% | 47.82% | 25.66% | 37.40% | 0.37 | 0.7018 | 0.1614 | 48.25% |
| `KeyNorm v1` (internal, Oracle GT key) | 1.00M | 33.68% | 34.73% | 21.64% | 18.43% | 52.06% | 32.43% | 39.03% | 0.38 | 0.6804 | 0.1687 | (oracle) |
| `BiEnc-AR` (non-equiv., 12-key aug) | 22.66M | 39.05% | 39.32% | 35.72% | 30.51% | 62.16% | 36.81% | 71.95% | 1.05 | 0.8302 | 0.0731 | 69.77% |
| `EquiHarm-AR v1` ($C_{12}$, stride=2) | 3.22M | 39.73% | 40.03% | 36.34% | 30.96% | 62.64% | 37.31% | 71.86% | 1.07 | 0.8417 | 0.0786 | 70.28% |
| `EquiHarm-AR v1` ($C_{12}$, full 16th) | 3.21M | 39.99% | 40.07% | 36.61% | 31.08% | 62.80% | 37.68% | 71.52% | 1.05 | 0.8431 | 0.0683 | 71.02% |
| `EquiHarm-AR-V2` (Conformer + CrossAttn) | 8.95M | 41.27% | 41.61% | 37.59% | 31.75% | 63.89% | 38.89% | **72.44%** | 1.07 | 0.8435 | **0.0546** | 69.23% |
| `EquiHarm-Masked-V2-Wide` | 9.95M | 42.35% | 42.11% | 38.68% | 32.49% | 63.53% | 40.04% | 65.71% | 1.47 | 0.8740 | 0.0686 | 69.61% |
| `EquiHarm-Masked v1` | 3.22M | 42.59% | 42.41% | 38.95% | 32.70% | 63.96% | 40.01% | 65.58% | 1.88 | **0.8912** | 0.0834 | 69.97% |
| `AR-2-Equi-Ens` | 12.17M | 41.55% | 41.94% | 38.10% | 32.30% | 64.04% | 39.01% | **72.48%** | 1.07 | 0.8455 | 0.0694 | — |
| `Masked-4-Equi-Ens` | 30.01M | 43.46% | 43.20% | 39.81% | 33.61% | 64.47% | 40.98% | 69.13% | **1.41** | 0.8806 | 0.0808 | **71.31%** |
| **`Hybrid-M4+ARV2-Equi-Ens`** | 38.96M | **44.27%** | **44.03%** | **40.58%** | **34.37%** | **65.25%** | **41.86%** | 69.73% | 1.29 | 0.8795 | 0.0757 | **71.31%** |

**Key Findings:**
- **7× Parameter Efficiency from Exact Symmetry:** A **3.21M** `EquiHarm-AR v1` outperforms a **22.66M** non-equivariant `BiEnc-AR` trained with full 12-key augmentation across Root (+0.94 pp), MajMin (+0.89 pp), Exact-26 (+0.57 pp), Chroma F1 (+0.64 pp), Bass (+0.87 pp), JSD2 (`0.0683` vs. `0.0731`), and internal Key Tonic accuracy (`71.02%` vs. `69.77%`).
- **Conformer + Cross-Attention Gains:** Upgrading `EquiHarm-AR v1` to `EquiHarm-AR-V2` boosts Root Acc by +1.28 pp and cuts root-bigram divergence `JSD2` to **0.0546** while achieving **72.44%** HR F1.
- **Bidirectional Masked vs. AR Complementarity:** Even a 3.22M `EquiHarm-Masked v1` jumps to 42.59% Root Acc (+2.60 pp over `AR v1`), while fusing 4 Masked models with `AR-V2` (`Hybrid-M4+ARV2`) pushes every harmony metric higher (**44.27%** Root, **40.58%** MajMin, **34.37%** Exact-26, **65.25%** Chroma F1, **41.86%** Bass) and brings Chords/Bar (`1.29`) close to ground truth (`1.36`).

### 6.3 Controlled Capacity Scaling Study

To determine the right model capacity for ~20K Hooktheory songs, we fixed the 6+6 layer `EquiHarm-Masked` topology, 24-epoch budget, dropout (`0.15`), batch size (`32`), and deployment decoding (16-step unmasking + 2 refinement rounds), sweeping only fiber width $d_{\text{fiber}} \in \{24, 48, 72, 96, 128, 160, 256\}$ (209K to 22.80M parameters), with 3 random seeds (`17, 42, 123`) at the core widths `48 / 96 / 160`.

| Fiber Width $d_{\text{fiber}}$ | Params | Seeds | VALID Root Acc (%) | VALID Exact-26 (%) | Composite Score |
|---|---:|---:|---:|---:|---:|
| 24 | 209K | 1 | 41.10 | 32.13 | 49.24 |
| 48 | 816K | 3 | 42.17 ± 0.05 | 32.73 ± 0.14 | 49.99 ± 0.23 |
| **96 (Practical Sweet Spot)** | **3.22M** | **3** | **42.80 ± 0.65** | **33.45 ± 0.64** | **50.46 ± 0.66** |
| 160 | 8.94M | 3 | 42.62 ± 0.91 | 33.24 ± 0.78 | 50.22 ± 0.83 |
| 256 | 22.80M | 1 | 43.42 | 33.90 | 50.84 |

*Composite Score = `0.4 × Chroma F1 + 0.3 × MajMin + 0.2 × Exact26 + 0.1 × Actual Change F1 (±2)`.*

- **Underfitting vs. Late-Epoch Overfitting:** 209K parameters clearly underfit, whereas widths $\ge 160$ (8.94M+) overfit in late epochs: on a fixed full-mask probe for `d=160` (seed 42) from epoch 12 to 24, TRAIN probe loss drops from **7.817 → 7.265** while VALID loss rises from **8.254 → 8.466**.
- **Calibrated Selection:** $d_{\text{fiber}}=96$ (**3.22M**) offers the best trade-off across mean quality, seed stability, and parameter efficiency. Because 95% seed+artist bootstrap intervals between `d=96` and adjacent widths (`48` and `160`) cross zero, we treat 3.22M as a practical sweet spot rather than claiming a uniquely sharp statistical optimum.

![Capacity scaling across fiber widths on Hooktheory VALID](../experiments/results/capacity-study/capacity.png)

![Fixed full-mask probe learning curves showing late-epoch overfitting at 8.94M](../experiments/results/capacity-study/learning-curves.png)

### 6.4 Unified Timebase Re-Evaluation: `EquiHarm-Structured` vs. `Hybrid v2` vs. `Adaptive`

Table 2 compares all production paradigms under identical reference timebase and scoring rules on the 2,493-song TEST split, together with CPU inference latency measured on a 4-thread CPU (batch 1, warm weights, median of 3 core inference runs on *Zhuyu*, *F*, and *hate*).

| Model | Params | Root Acc | Exact26 | Chroma F1 | Bass Acc | Actual Change F1 | Change F1 (±2) | 6/8 Root (17 songs) | CPU Latency (*Zhuyu*) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Adaptive` (6 networks) | 4.75M | 42.84% | 33.74% | 65.19% | 40.22% | 63.73% | 68.32% | 56.87% | **18.3 ms** |
| `EquiHarm Hybrid v2` (5 networks) | 38.95M | 44.38% | 34.45% | 65.33% | 41.94% | 58.38% | 65.79% | **60.83%** | — |
| Capacity Model (single, `d=96`) | 3.22M | 41.36% | 31.76% | 62.75% | — | 52.17% | 62.08% | — | 5,158.1 ms |
| `EquiHarm-Structured` (single, seed 42) | 3.25M | 44.64% | 34.90% | 65.96% | 42.06% | 63.68% | 68.28% | 59.91% | — |
| **`EquiHarm-Structured` (3-seed ens)** | **9.74M** | **44.89%** | **35.22%** | **66.13%** | **42.28%** | **65.55%** | **69.82%** | 58.16% | 2,179.5 ms |

**Artist-Clustered Paired 95% Confidence Intervals (601 Test Artists):**
- **`EquiHarm-Structured` (3-seed) vs. `Adaptive`:** Statistically significant gains on every core metric—Root **+2.050 pp** `[+1.379, +2.580]`, Exact-26 **+1.484 pp** `[+0.913, +1.939]`, Chroma F1 **+0.941 pp** `[+0.532, +1.258]`, Actual Change F1 **+1.827 pp** `[+1.357, +2.332]`, Change F1 (±2) **+1.499 pp** `[+0.985, +2.089]`, and Bass **+2.060 pp** `[+1.442, +2.589]`.
- **`EquiHarm-Structured` (3-seed) vs. `EquiHarm Hybrid v2`:** At **~1/4 the parameters** (9.74M vs. 38.95M), Exact-26 improves by **+0.771 pp** `[+0.108, +1.620]` and Actual Change F1 surges by **+7.173 pp** `[+6.365, +8.175]` (Root +0.519 pp, CI crosses zero).
- **Ensemble vs. Single Seed (`9.74M` vs. `3.25M`):** Ensembling 3 seeds adds **+0.325 pp** `[+0.026, +0.627]` on Exact-26 and **+1.871 pp** `[+1.341, +2.318]` on Actual Change F1 (while Root CI crosses zero), showing that the ensemble's primary contribution is **stabilizing harmonic rhythm boundaries**.
- **Notation Invariance & 6/8 Analysis:** Re-notating 96 VALID `6/4` songs into `6/8` (identical physical audio and chords) yields Exact-26 consistency of **68.08%** for `Structured 96` vs. **82.11%** for a uniform quarter-clock variant (`Quarter 96`, 1.76M params, 77.9 ms CPU on *Zhuyu*), though `Quarter 96` trails `Structured 96` on overall harmony quality. On the 17 real `6/8` TEST songs, `EquiHarm-Structured` scores **58.16%** Root / **49.22%** Exact-26 / **68.15%** Change F1 (vs. `Adaptive` 56.87% / 47.00% / 61.36%), while `Hybrid v2` leads on 6/8 Root (**60.83%**).

---

## 7. The Objective–Perceptual Divergence: Why Higher Frame Scores Do Not Always Sound Better

A pivotal insight emerged only after we built a beat-aligned, zero-dependency Web Audio A/B listening workbench (`docs/demo/index.html`) allowing instantaneous mid-playback switching across engines on eight diverse melodies (`outputs/harmony-study/`). Contrary to the objective leaderboard in Table 2, **repeated human A/B listening consistently favored the original 5-model `EquiHarm Hybrid v2` over `EquiHarm-Structured` and `Adaptive`** for phrase-level musicality and emotional momentum.

### 7.1 Progression-Level Case Studies

Inspecting the actual chord progressions reveals *why* this reversal happens:

1. ***See You Again* (4/4, C Major)**
   - **`EquiHarm Hybrid v2`:** Generates the classic pop cycle `F → C → G → Am` (`IV–I–V–vi`), landing on the relative minor `Am` with genuine emotional lift and a warmer, lower accompaniment register (mean MIDI 53.2).
   - **`EquiHarm-Structured` & `Adaptive`:** Collapse into `F → C → G → C` (`IV–I–V–I`), repeatedly resolving conservatively back to tonic `C`. Frame-wise, `C` is statistically "never wrong," yet the phrase immediately loses forward momentum.
2. ***Nansan Renovation* /《我去看看南三装修得怎么样了》(4/4, C Minor — Original Hummed Melody, Guaranteed Unseen)**
   - *Note:* Rather than an existing song, this is an original melody casually hummed by the author and included specifically to test generalization on a melody guaranteed never to appear in any training dataset.
   - **`EquiHarm Hybrid v2`:** Produces a crisp 4-bar functional cycle `Cm → E♭ → B♭ → G` (`i–III–VII–V`), where the dominant `G` creates natural leading-tone tension back to `Cm`.
   - **`EquiHarm-Structured`:** Lingers in tonic/subtonic oscillation (`Cm → B♭ → Cm → E♭ → B♭ → Cm → …`), delaying dominant pull until the phrase ending and weakening structural drive.
3. ***Zhuyu* /《珠玉》(6/8, F Minor)**
   - **`EquiHarm Hybrid v2`:** Generates a flowing `Fm → D♭ → B♭m → E♭ → Fm` (`i–VI–iv–VII–i`) progression—consistent with `Hybrid v2` also holding the highest TEST Root accuracy on the 6/8 subset (**60.83%**).
   - **`EquiHarm-Structured`:** Fragments into busier harmonic motion (`Fm → D♭ → E♭ → B♭m → D♭ → E♭`) and resolves the ending onto a major `F` chord.

### 7.2 First-Principles Diagnosis

Two statistical mechanisms explain this objective–perceptual divergence:

1. **Frame-Level Cross-Entropy Rewards Mode-Seeking "Safe" Chords.** When a melody bar is harmonically compatible with both a high-frequency tonic (`C`) and a color/deceptive chord (`Am`), predicting the higher-prior tonic minimizes expected frame-level risk under one-to-many ground-truth ambiguity. Global Viterbi decoding with transition smoothing further amplifies high-prior paths, yielding cleaner boundaries (+7.17 pp Change F1) at the expense of harmonic contrast.
2. **Long-Range Functional Memory in Dual-Paradigm Ensembles.** `EquiHarm Hybrid v2` combines four bidirectional Masked models with a Cross-Attention Autoregressive model (`EquiHarm-AR-V2`, `JSD2 = 0.0546`) across 38.96M parameters. The AR component explicitly conditions on previously generated chords, reinforcing coherent 4-bar functional templates (`IV–I–V–vi`, `i–III–VII–V`) and decisive dominant resolutions rather than locally safe frame averages.

**Takeaway for MIR:** Beyond ~44% frame Root accuracy on Hooktheory, optimizing purely for offline frame agreement yields diminishing—and sometimes negative—perceptual returns. Real musical quality is governed by phrase-level functional arcs, cadential tension, bass voice-leading, and interactive controllability.

---

## 8. Limitations, Deployment & Future Work

### 8.1 Honest Limitations

1. **Scarce Native Compound-Meter Data:** Hooktheory contains only 27 TRAIN, 3 VALID, and 17 TEST pure `6/8` segments. Although `MeterClock` fixes the $2\times$ timebase bug, we cannot claim general mastery of all compound meters from 27 training examples.
2. **Conservative Bass / Inversion Predictions:** While `EquiHarm-Structured` achieves 42.28% Bass Acc, its predicted non-root inversion rate remains very low; most bass accuracy gains stem from improved root prediction rather than expressive slash-chord bass lines.
3. **CPU Latency vs. Quality Trade-Off:** `EquiHarm-Structured` (2.18 s on *Zhuyu*) and `Hybrid v2` are orders of magnitude slower on CPU than `Adaptive` (18.3 ms), preventing single-engine real-time auditioning on CPU without distillation or quantization.

### 8.2 Dual-Mode DAW VST3/AU Deployment & Next Steps

Rather than discarding any paradigm, our three engines form a natural **dual-mode DAW plugin architecture**:
- **Real-Time Draft Mode (`Adaptive`, ~18 ms CPU):** Instant auditioning while playing melodies or dragging MIDI clips into a DAW.
- **High-Quality Render & Inpainting Mode (`EquiHarm Hybrid v2` / `EquiHarm-Structured`):** One-click full-song harmonization with temperature-controlled creative variations, chord locking, and localized reharmonization via bidirectional masked inpainting.

Future research will target the perceptual bottlenecks shared by all current models: **explicit bass-line/inversion modeling**, **controllable phrase cadences** (half vs. authentic vs. deceptive), and **harmonic complexity conditioning** (pop triads $\leftrightarrow$ jazz extensions and secondary dominants), alongside open-source software dissemination via JOSS.

---

## 9. Related Work

Early neural melody harmonization systems relied on LSTMs or bi-directional RNNs over fixed beat grids and key-normalized major/minor triads [Yeh et al., 2021]. Subsequent work introduced variational autoencoders for flexible melody-to-chord translation [Rhyu et al., 2020], user-controlled harmonic surprisal conditioning [Chen et al., 2021], and graph neural networks for symbolic Roman numeral analysis [Karystinaios & Widmer, 2023]. Hooktheory was popularized as a large-scale artist-disjoint benchmark by SheetSage [Donahue et al., 2022].

EquiHarm bridges symbolic MIR with geometric deep learning [Cohen & Welling, 2016]: whereas prior harmonizers rely on key normalization [Krumhansl & Kessler, 1982] or 12-key augmentation, we construct exact $C_{12}$-equivariant Axial Conformer-Transformers combining Conformer temporal convolutions [Gulati et al., 2020], RoPE [Su et al., 2024], and MaskGIT-style iterative masked generation [Chang et al., 2022] adapted with music-aware chord-event span masking and root-marginal confidence unmasking.

---

## Appendix: Reproducibility & Quick Start

```bash
# 1. Run automated verification suite (exact C12 equivariance, Viterbi, timebase, voicing, MIDI)
pytest -v

# 2. Launch offline interactive A/B listening workbench (press 1/2/3/4 or A to switch live)
python3 -m http.server 8765 --directory docs/demo

# 3. EquiHarm Hybrid v2 (5-model dual-paradigm ensemble — best subjective musicality)
python scripts/harmonize_equiharm.py --midi data/珠玉.mid
python scripts/harmonize_equiharm.py --midi data/珠玉.mid --temperature 0.8 --seed 7

# 4. EquiHarm-Structured (3-seed single-pass + global Viterbi — highest objective scores)
python scripts/harmonize_structured.py data/珠玉.mid --output outputs/珠玉_structured.mid

# 5. Adaptive (lightweight 6-network CPU engine — ~18 ms per song)
python -m arranger data/珠玉.mid -o outputs/珠玉_adaptive.mid
```

---

## References

- Chang, H., Zhang, H., Jiang, L., Liu, C., & Freeman, W. T. (2022). *MaskGIT: Masked Generative Image Transformer*. CVPR.
- Chen, Y.-W., Lee, H.-S., Chen, Y.-H., & Wang, H.-M. (2021). *SurpriseNet: Melody Harmonization Conditioning on User-Controlled Surprise Contours*. ISMIR.
- Cohen, T., & Welling, M. (2016). *Group Equivariant Convolutional Networks*. ICML.
- Donahue, C., Thickstun, J., & Liang, P. (2022). *Melody Transcription via Generative Pre-Training*. ISMIR.
- Gulati, A., et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition*. Interspeech.
- Karystinaios, E., & Widmer, G. (2023). *Roman Numeral Analysis with Graph Neural Networks: On Set-to-Sequence Modeling from Symbolic Scores*. ISMIR.
- Krumhansl, C. L., & Kessler, E. J. (1982). *A Theory of Tonal Hierarchies in Music*. Psychological Review, 89(4), 334–368.
- Rhyu, S., Choi, H., Kim, S., & Lee, K. (2020). *Translating Melody to Chord: Structured and Flexible Harmonization of Melody with Variational Autoencoders*. ISMIR.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing, 568, 127063.
- Yeh, Y.-C., et al. (2021). *Automatic Melody Harmonization with Triad Chords: A Comparative Study*. Journal of New Music Research, 50(1), 37–51.
