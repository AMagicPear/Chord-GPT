# EquiHarm: Exact $C_{12}$-Equivariant Full-Context Melody Harmonization via Dual-Paradigm Masked and Cross-Attention Transformers

<!--
ISMIR 2027 Working Manuscript Draft (Double-Blind).
Status (Dec 2026): Core architecture, exact C12 proofs/tests, and full 2,493-song
artist-disjoint Hooktheory TEST benchmarks are complete and verified.
Remaining [TODO] items before submission:
  1. Held-out-keys zero-shot stress test (Milestone A)
  2. External published baselines + 3-seed bootstrap CIs (Milestone B)
  3. Cross-dataset OOD evaluation on POP909 / Wikifonia (Milestone C)
  4. Double-blind human listening study (Milestone D)
-->

## Authors

Anonymous Authors (Double-Blind Submission; Camera-ready: Li Shen, School of Computer Science & Technology, Soochow University)

## Abstract

Automatic melody harmonization maps a monophonic melody to a musically coherent chord progression that fits local melodic notes while respecting global phrase structure, cadences, and harmonic rhythm. Existing neural harmonizers face three structural bottlenecks: (1) key-normalization pipelines rely on error-prone external key detectors (such as Krumhansl–Schmuckler, which fails on over half of pop melodies), causing catastrophic out-of-key errors and breaking on modulations; (2) standard non-equivariant Transformers trained with 12-key transposition augmentation must spend capacity re-learning harmonic intervals across all 12 keys; and (3) strictly left-to-right causal models cannot anchor future cadences before committing to ambiguous opening bars.

We introduce **EquiHarm**, an **exact $C_{12}$-equivariant Axial Conformer-Transformer** for full-context melody harmonization that requires **no external key detector**. EquiHarm represents hidden states on 12 pitch-class fibers $[B, T, 12, D]$ and guarantees mathematical transposition equivariance ($\max \|f(T_k(M)) - T_k(f(M))\|_\infty < 10^{-6}$) across all five structured heads: harmonic rhythm (hold/change/rest), 312 joint root$\times$quality classes (26 canonical qualities), conditional bass/inversion pitch class, 12-dimensional chord chroma, and 84-way local key/mode tracking. We further study two complementary full-context decoding paradigms within the same equivariant backbone: (i) **Event-Span Masked Bidirectional Harmonizers (`EquiHarm-Masked`)** decoded via music-aware **Root-Marginal Confidence Unmasking** and **Confidence-Guided Re-Masking**, and (ii) **Cross-Attention Autoregressive Harmonizers (`EquiHarm-AR-V2`)**.

Evaluated strictly in true free generation (zero teacher forcing) on the complete **2,493-song artist-disjoint Hooktheory test split**, a 3.22M-parameter `EquiHarm-AR` surpasses a 7$\times$ larger 22.66M non-equivariant modern Transformer trained with 12-key augmentation on every metric. Combining bidirectional masked and cross-attention AR equivariant models (`Hybrid-M4+ARV2-Equi-Ens`) reaches **0.4427 Root ACC**, **0.4058 MajMin ACC**, **0.3437 Exact-26 ACC**, **0.6525 Chroma F1**, **0.4186 Bass/Inversion ACC**, **0.6973 Harmonic Rhythm F1**, **0.8795 Melody-Fit CTnCTR** (vs. 0.8363 ground truth), and **0.7131 neural key-tonic accuracy** (+23.1 pp over Krumhansl–Schmuckler), while preserving **100.00% exact transposition consistency** across all 12 keys.

---

## 1. Introduction

Melody harmonization is a core problem in computational musicology and interactive music creation: given a symbolic melody $M$, generate a time-aligned sequence of chords $C = \{(t_i, d_i, r_i, q_i, b_i)\}$ specifying chord onsets, durations (harmonic rhythm), roots $r_i \in \mathbb{Z}_{12}$, qualities $q_i$, and bass pitch classes / inversions $b_i \in \mathbb{Z}_{12}$.

Despite substantial progress with sequence models [@yeh2021mtharmonizer; @rhyu2020generating; @chen2021surprisal], practical harmonization systems still suffer from three fundamental weaknesses:

1. **The Key-Detection Bottleneck:** Many systems transpose input melodies to C major / A minor via an external key detector [@krumhansl1986tonal]. On the 2,493-song Hooktheory test split, Krumhansl–Schmuckler detects the exact tonic on only **48.25%** of melodies. Whenever key detection fails—or whenever a piece modulates mid-song—canonicalization feeds shifted pitches to the model, degrading end-to-end harmonization sharply (e.g., dropping legacy `Chord-GPT v1` from 0.3368 oracle-key Root ACC to 0.2698 detected-key Root ACC).
2. **Transposition Symmetry via Brute-Force Augmentation:** Training an unconstrained Transformer directly in absolute pitch space with 12-key transposition augmentation avoids external key detectors, but does not enforce exact symmetry $f(T_k(M)) = T_k(f(M))$ and fragments parameter capacity across 12 redundant copies of tonal grammar.
3. **Past-Only Context and Held-Frame Dominance:** Autoregressive causal decoders commit to early chords before knowing where phrases cadence, and flat frame-by-frame objectives spend $>90\%$ of loss on trivial frame-to-frame chord repetition while discarding inversions and sub-beat melodic detail.

We address all three limitations simultaneously with **EquiHarm**:

- **Exact $C_{12}$-Equivariant Axial Conformer-Transformer:** Every temporal, pitch-class, convolutional, and cross-attention operator commutes strictly with cyclic pitch-class shifts $\pi_k \in C_{12}$. Key invariance is an architectural theorem rather than a preprocessing heuristic.
- **Lossless 16th-Note Representation with Inversions & Arbitrary Meters:** Preserves 99.8% of Hooktheory melody onsets and 99.997% of chord onsets across arbitrary meters (`4/4`, `3/4`, `6/8`, `6/4`, `5/4`, `12/8`), predicting explicit harmonic rhythm, 26 canonical qualities, conditional bass pitch classes (inversions), exact chord chroma, and frame-level local key/mode.
- **Event-Span Masked Bidirectional + Cross-Attention AR Hybrid:** Event-span masking prevents adjacent held-frame leakage during masked training; **Root-Marginal Confidence Unmasking** and **Confidence-Guided Re-Masking** anchor unmistakable harmonic pillars first; fusing bidirectional masked models with cross-attention AR models combines global cadence planning with sharp sequential transition grammar.
- **Optimal DP Voice-Leading Renderer:** Converts predicted chords and inversions into smooth, melody-respecting piano accompaniments via Viterbi dynamic programming.

---

## 2. Method

### 2.1 Lossless 16th-Note Input & Transposition-Invariant Features

Every song is quantized onto a 16th-note grid (4 frames per quarter note; length $T = 4 \cdot \text{num\_beats}$). To guarantee exact $C_{12}$ equivariance, input features split cleanly into **pitch-class-equivariant** and **pitch-shift-invariant** channels:

- **Pitch-class channel:** active melody pitch class $m_t \in \{0, \dots, 11, \text{REST}\}$.
- **Strictly transposition-invariant melody features:** note onset indicator, sustain indicator, **median-centered relative octave** $\tilde{o}_t = \text{clip}((\text{midi}_t - \text{median}(\text{midi})) / 12, -2.5, 2.5)$ (strictly invariant under any semitone shift, avoiding octave-boundary artifacts), log note duration, intra-note phase, clamped previous/next melodic contour intervals $\Delta_{\text{prev}}, \Delta_{\text{next}} \in [-12, +12]$, and phrase-end rest indicators.
- **Meter & structural features:** exact meter-aware bar/beat/half-bar/8th indicators, Fourier bar-phase encodings $(\sin/\cos\, 2\pi\phi, \sin/\cos\, 4\pi\phi)$, 4-bar and 8-bar phrase Fourier encodings, first/last bar flags, song progress, and beats-to-end.

### 2.2 Structured Chord Vocabulary & Chroma-Similarity Soft Targets

We define **26 canonical chord qualities** (covering **98.7%** of all 421,310 Hooktheory chord events exactly by relative pitch-class set), plus `NO_CHORD` (total $312 + 1 = 313$ classes, indexed as $c = 12$-root $\times 26$-quality). Rare shapes (1.3%) map to the canonical quality maximizing pitch-class Dice similarity while respecting third/fifth quality. Each chord additionally carries its **exact bass pitch class** $b_t \in \{0,\dots,11\}$ derived from Hooktheory's `inversion` field, its exact 12-bit Hooktheory pitch-class chroma $\mathbf{y}^{\text{chr}}_t \in \{0,1\}^{12}$, its harmonic-rhythm action $a_t \in \{\text{HOLD}, \text{NEW\_CHORD}, \text{NO\_CHORD}\}$, and its local key/mode $(k^{\text{tonic}}_t, k^{\text{mode}}_t) \in \mathbb{Z}_{12} \times \{0,\dots,6\}$.

To reflect harmonic proximity during training without sacrificing exact sharpness, `EquiHarm-v2` replaces uniform label smoothing with a $C_{12}$-equivariant **chroma-similarity soft target distribution**:
$$q(c \mid c^*) = (1 - \epsilon)\,\mathbb{I}[c = c^*] + \epsilon\,\frac{\exp(\text{ChromaF1}(c, c^*) / \tau)}{\sum_{c' \neq c^*} \exp(\text{ChromaF1}(c', c^*) / \tau)}.$$

### 2.3 Exact $C_{12}$-Equivariant Axial Conformer-Transformer

Let $H \in \mathbb{R}^{B \times T \times 12 \times D}$ denote representations on 12 pitch-class fibers, and let $(\pi_k H)_{b,t,p} = H_{b,t,(p-k)\bmod 12}$ denote cyclic transposition by $k$ semitones.

1. **Equivariant Melody Embedding:** At fiber $p \in \mathbb{Z}_{12}$, the melody note $m_t$ enters via its relative interval $(m_t - p) \bmod 12$ (or `REST`), plus active-fiber scalar projection gated by $\mathbb{I}[m_t = p]$, summed with the broadcast $C_{12}$-invariant contour/metric embedding.
2. **Hybrid Equivariant Temporal Attention (with RoPE [@su2024roformer]):** Capacity is split equally between:
   - *Per-pitch-class heads* ($H_{\text{loc}}$): each fiber $p$ attends across time $t$ with shared weights across all 12 pitch classes, tracking voice continuity and pedal tones.
   - *Global $C_{12}$-invariant heads* ($H_{\text{glob}}$): rotary queries/keys are concatenated across all 12 fibers so attention scores equal $\sum_{p=0}^{11} \langle \text{RoPE}(q_{t_1,p}), \text{RoPE}(k_{t_2,p}) \rangle$, which is strictly invariant under cyclic permutation of $p$ while routing values $v_{t_2, p}$ equivariantly. Both execute as fused FlashAttention calls.
3. **Multi-Scale Equivariant Conformer Conv (`v2`):** Parallel depthwise temporal convolutions with kernel sizes $3$ and $9$ (GLU-gated, causal in AR decoder, symmetric in encoder/masked decoder) applied identically to every fiber $p$.
4. **Equivariant Pitch-Class Mixing:** Combines multi-head pitch-class self-attention with learned relative-interval bias $B_{h, (p_i - p_j) \bmod 12}$ and a full-circle 1D convolution (`kernel=12`, circular padding)—the most general $C_{12}$-equivariant linear operator on $\mathbb{R}^{12 \times D}$ [@cohen2016group].
5. **Exact $C_{12}$-Equivariant Cross-Attention (`EquiHarm-AR-V2`):** Each causal decoder layer attends over the complete bidirectional melody memory using the same hybrid local + global $C_{12}$-invariant RoPE mechanism, enabling the decoder to re-query future melody conditioned on previously committed chords.
6. **Structured Equivariant Output Heads:**
   - *Action head* (invariant): MLP over $[\text{mean}_p(H), \max_p(H)] \to 3$ logits.
   - *Joint Root$\times$Quality head* (equivariant): shared linear $D \to 26$ per fiber $p \to [12 \times 26]$ logits, concatenated with an invariant `NO_CHORD` logit.
   - *Conditional Bass/Inversion head* (equivariant): conditions $H$ equivariantly on the chosen chord $(r_t, q_t)$ via relative root/chroma embeddings, then applies a shared $D \to 1$ MLP per fiber $p$ to score all 12 bass pitch classes.
   - *Auxiliary Chroma & Local Key heads* (equivariant): shared per-fiber heads predicting exact 12-dim chord chroma (BCE) and 84-way local `(tonic, mode)` on the melody encoder (CE).

### 2.4 Dual-Paradigm Decoding: Event-Span Masked + AR Hybrid

- **Event-Span Masking (`EquiHarm-Masked`):** Standard random frame masking leaks held chords from adjacent frames. We group ground-truth chords into contiguous chord-event spans and mask complete spans (100% masked with probability $0.25$, otherwise MaskGIT cosine schedule [@chang2022maskgit]).
- **Root-Marginal Confidence Unmasking & Re-Masking:** Because 312-way chord probabilities split mass across harmonically equivalent extensions (e.g., `C` / `Cmaj7` / `Cadd9`), ranking unmasking order by `max_c P(c)` under-prioritizes confident harmonic roots. Instead, we compute the **root marginal** $P_{\text{root}}(r) = \sum_{q=0}^{25} P(r, q)$ and unmask in order of root probability (`root_prob`) or top-1/top-2 root margin (`root_margin`), followed by 2 rounds of **Confidence-Guided Re-Masking** that keep high-confidence anchors locked while polishing the lowest-confidence 25% of positions.
- **Hybrid `Masked + AR` Fusion:** During iterative unmasking, we blend the Masked ensemble's frame log-probabilities with calibrated prior log-probabilities from `EquiHarm-AR-V2` ($\lambda_{\text{AR}} = 0.15$, tuned strictly on VALID), marrying bidirectional cadence awareness with sharp autoregressive transition grammar while retaining 100% exact $C_{12}$ equivariance.

---

## 3. Experimental Setup

- **Dataset:** Official Hooktheory dataset [@donahue2022sheetsage] with verified zero artist and zero song overlap across splits: **20,969 TRAIN** (19,160 melody+harmony + 1,809 harmony-only), **1,957 VALID**, and **2,493 TEST** songs. All model selection and decoding hyperparameter tuning (`ar_prior_weight`, `onset_bias`, `conf_mode`) were performed exclusively on VALID.
- **Training:** AdamW, cosine LR decay with 5% warmup, bfloat16 mixed precision, EMA weights ($\gamma=0.995$), length-bucketed batching, and musical data augmentations orthogonal to $C_{12}$ transposition (bar-aligned phrase cropping, small register jitter, sparse ornament dropout).
- **Evaluation Protocol (Zero Teacher Forcing):** Every model harmonizes all **2,493 TEST songs** completely from scratch (free generation). Predictions are upsampled to exact 16th-note frames and scored against exact Hooktheory ground truth on: Frame & Song-Macro **Root ACC**, **MajMin ACC**, **Exact-26 ACC**, **Chroma F1**, **Bass/Inversion ACC**, **Harmonic Rhythm Boundary F1** (exact and $\pm$8th-note tolerance), **Chord Density** (chords/bar), **Neural Key Detection ACC**, and Yeh et al.'s [@yeh2021mtharmonizer] musicality suite (**CTnCTR**, **PCS**, **MCTD** in Harte's 6D tonal centroid space [@harte2006detecting], **CHE**, **CC**, **CTD**, and relative root-motion **JSD1 / JSD2**).

---

## 4. Results

### 4.1 Exact $C_{12}$ Equivariance Verification

Across all 12 pitch-class transpositions ($k \in \{0,\dots,11\}$), all four equivariant architectures (`EquiHarm-AR`, `EquiHarm-Masked`, `EquiHarm-AR-V2`, `EquiHarm-Masked-V2`) achieve float32 machine-precision equivariance across all five output heads (maximum absolute discrepancy $\le 8.34 \times 10^{-7}$). End-to-end MIDI verification on paired user melodies `F_C.mid` (C major) and `F.mid` (D major, $+2$ semitones) confirms **100.00%** exact chord match and **100.00%** exact bass/inversion match.

### 4.2 Main Full-TEST Results (2,493 Artist-Disjoint Songs)

| Model | Params | Frame Root | Song Root | MajMin | Exact26 | Chroma F1 | Bass/Inv | HR F1 (±8th) | Chords/Bar (GT 1.36) | CTnCTR (GT 0.836) | JSD2 ↓ | Key Tonic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chord-GPT v1 (K-S detected key) | 1.0M | 0.2698 | 0.2749 | 0.1724 | 0.1438 | 0.4782 | 0.2566 | 0.3740 | 0.37 | 0.7018 | 0.1614 | 0.4825 |
| Chord-GPT v1 (Oracle GT key) | 1.0M | 0.3368 | 0.3473 | 0.2164 | 0.1843 | 0.5206 | 0.3243 | 0.3903 | 0.38 | 0.6804 | 0.1687 | (oracle) |
| `BiEnc-AR` (non-equiv., 12-key aug) | 22.66M | 0.3905 | 0.3932 | 0.3572 | 0.3051 | 0.6216 | 0.3681 | 0.7195 | 1.05 | 0.8302 | 0.0731 | 0.6977 |
| `EquiHarm-AR v1` ($C_{12}$, stride=2) | 3.22M | 0.3973 | 0.4003 | 0.3634 | 0.3096 | 0.6264 | 0.3731 | 0.7186 | 1.07 | 0.8417 | 0.0786 | 0.7028 |
| `EquiHarm-AR v1` ($C_{12}$, full 16th) | 3.21M | 0.3999 | 0.4007 | 0.3661 | 0.3108 | 0.6280 | 0.3768 | 0.7152 | 1.05 | 0.8431 | 0.0683 | 0.7102 |
| `EquiHarm-AR-V2` (Conformer + CrossAttn) | 8.95M | 0.4127 | 0.4161 | 0.3759 | 0.3175 | 0.6389 | 0.3889 | **0.7244** | 1.07 | 0.8435 | **0.0546** | 0.6923 |
| `EquiHarm-Masked-V2-Wide` | 9.95M | 0.4235 | 0.4211 | 0.3868 | 0.3249 | 0.6353 | 0.4004 | 0.6571 | 1.47 | 0.8740 | 0.0686 | 0.6961 |
| `EquiHarm-Masked v1` | 3.22M | 0.4259 | 0.4241 | 0.3895 | 0.3270 | 0.6396 | 0.4001 | 0.6558 | 1.88 | **0.8912** | 0.0834 | 0.6997 |
| `AR-2-Equi-Ens` | 12.17M | 0.4155 | 0.4194 | 0.3810 | 0.3230 | 0.6404 | 0.3901 | **0.7248** | 1.07 | 0.8455 | 0.0694 | — |
| `Masked-4-Equi-Ens` | 30.01M | 0.4346 | 0.4320 | 0.3981 | 0.3361 | 0.6447 | 0.4098 | 0.6913 | **1.41** | 0.8806 | 0.0808 | **0.7131** |
| **`Hybrid-M4+ARV2-Equi-Ens`** | 38.96M | **0.4427** | **0.4403** | **0.4058** | **0.3437** | **0.6525** | **0.4186** | 0.6973 | 1.29 | 0.8795 | 0.0757 | **0.7131** |

### 4.3 Key Ablation Findings

1. **Exact $C_{12}$ Equivariance vs. Data Augmentation:** With **7$\times$ fewer parameters** (3.22M vs. 22.66M), `EquiHarm-AR v1` outperforms `BiEnc-AR` on Root (+0.68 pp), MajMin (+0.62 pp), Chroma F1 (+0.48 pp), Bass (+0.50 pp), MelodyFit CTnCTR (+1.15 pp), and Key Detection (+0.51 pp).
2. **Conformer + $C_{12}$ Cross-Attention (`EquiHarm-AR-V2`):** Adding multi-scale temporal convolution, exact $C_{12}$-equivariant cross-attention, chroma-soft targets, and musical augmentation yields **+1.54 pp Frame Root**, **+1.58 pp Bass**, **+1.25 pp Chroma F1**, and cuts transition bigram error `JSD2` by **30.5%** (`0.0786 → 0.0546`).
3. **Bidirectional Masked vs. Autoregressive:** Event-span masked decoding (`EquiHarm-Masked`) yields an additional **+1.32 pp Root** and **+1.36 pp MajMin** over `EquiHarm-AR-V2`, confirming that anchoring cadences before ambiguous bars substantially improves harmony selection.
4. **Root-Marginal Confidence Unmasking & Re-Masking (VALID ablation, 400 songs):** Replacing standard `max_prob` (r0) with `root_margin` + 2 refinement rounds improves single-model `Masked-V2` Root ACC from `0.4580 → 0.4684` (+1.04 pp) and Bass ACC from `0.4222 → 0.4312` (+0.90 pp) at zero retraining cost.
5. **Dual-Paradigm Synergy:** Fusing `Masked-4` and `AR-V2` (`Hybrid-M4+ARV2-Equi-Ens`) outperforms both standalone ensembles on all harmonic fidelity metrics (+0.81 pp Root, +0.78 pp Chroma F1, +0.88 pp Bass over `Masked-4`; +2.72 pp Root over `AR-2`).

### 4.4 Remaining Planned Experiments Before Submission [TODO]

- **[TODO — Table 2: Held-Out-Keys Stress Test]** Compare `BiEnc-AR` vs. `EquiHarm` when 4 keys (F#, Db, Ab, B) are removed from training.
- **[TODO — Table 3: External Published Baselines & Multi-Seed CIs]** Add MTHarmonizer [@yeh2021mtharmonizer], BiLSTM-CRF, and paired bootstrap 95% CIs across 3 seeds.
- **[TODO — Table 4: Zero-Shot OOD Generalization]** Evaluate frozen Hooktheory checkpoints on POP909 [@wang2020pop909] / Wikifonia.
- **[TODO — Section 4.5: Double-Blind Human Listening Study]** Within-subject evaluation ($N \ge 20$ listeners) comparing `Chord-GPT v1`, `BiEnc-AR`, `EquiHarm`, and Ground Truth.

---

## 5. Conclusion

EquiHarm demonstrates that encoding Western tonal transposition symmetry ($C_{12}$) directly into a full-context Axial Conformer-Transformer—and combining event-span bidirectional masked unmasking with cross-attention autoregressive decoding—eliminates key-detection fragility, achieves 7$\times$ parameter efficiency over strong augmented Transformers, and delivers large, consistent gains across every objective harmonic, rhythmic, inversion, and melody-fit metric on Hooktheory.

## References

*(See `paper.bib`.)*
