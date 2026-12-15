# EquiHarm Research & Publication Roadmap

> **Updated:** December 2026 (post-EquiHarm-Structured & Adaptive arranger completion).
> **Primary Conference Target:** **ISMIR 2027** (expected deadline: March–April 2027).
> **Journal Track:** **TISMIR** (*Transactions of ISMIR*) or **IEEE/ACM TASLP**.
> **Parallel Software Track:** **JOSS** (*Journal of Open Source Software*, independent of algorithmic paper).
> **Optional Multimedia Track:** **ACM Multimedia 2027** (if Stage 5 audio-to-harmony interactive front end is added).

---

## Research Thesis

> **Can exact $C_{12}$ pitch-class transposition equivariance combined with single-pass global structured decoding (and dual-paradigm bidirectional masked / cross-attention autoregressive decoding) eliminate key-detection failure modes and substantially improve full-context melody harmonization?**

---

## Completed Milestones (Stages 0–4: DONE as of Dec 2026)

### Stage 0 — Rigorous Full-Test Benchmark [DONE]
- [x] Artist-disjoint Hooktheory split verified (0 artist overlap, 0 song overlap across 20,969 TRAIN / 1,957 VALID / 2,493 TEST).
- [x] Unified 16th-note evaluation suite (`harmonizer/metrics.py`): true free generation (zero teacher forcing), frame & song-macro Root / MajMin / Exact26 / Chroma F1 / Bass-Inversion / Harmonic Rhythm F1, plus Yeh et al. (ISMIR 2021) musicality metrics (CTnCTR, PCS, MCTD, CHE, CC, CTD, root-motion JSD1/JSD2) and neural key-detection accuracy.
- [x] Full 2,493-song TEST evaluation of legacy `Chord-GPT v1` (both K-S detected key `0.2698` Root and Oracle GT key `0.3368` Root) archived in `experiments/results/equiharm_test_full/`.

### Stage 1 — Exact $C_{12}$ Equivariance vs. Augmentation Control [DONE]
- [x] Implemented `EquiHarm-AR` (`[B, T, 12, D]` axial fibers, CircularPitchConv, relative-interval pitch attention, hybrid local + global $C_{12}$-invariant RoPE temporal attention).
- [x] Verified exact mathematical $C_{12}$ equivariance across all 12 transpositions and all 5 output heads (`< 8.4e-7` max float32 error) via `tests/test_harmonizer_v2.py`.
- [x] Controlled ablation against 7× larger modern non-equivariant `BiEnc-AR` (22.66M params + 12-key transposition augmentation): 3.22M `EquiHarm-AR` beats 22.66M `BiEnc-AR` on every accuracy metric on full 2,493-song TEST (`0.3973` vs `0.3905` Root, `0.3634` vs `0.3572` MajMin, `0.6264` vs `0.6216` Chroma F1, `0.3731` vs `0.3681` Bass).
- [x] Resolution ablation (`chord_stride=2` 8th-note vs `chord_stride=1` 16th-note, both with 16th-note melody encoder).

### Stage 2 — Full-Context Bidirectional Masked & Cross-Attention Conformer v2 [DONE]
- [x] `EquiHarm-Masked` with chord-event span masking (eliminating adjacent held-frame leakage) beats AR on full TEST (`0.4259` Root, `0.3895` MajMin, `0.6396` Chroma F1, `0.4001` Bass).
- [x] `EquiHarm-v2`: added multi-scale Conformer temporal conv (kernels 3+9), exact $C_{12}$-equivariant decoder cross-attention (`EquiHarm-AR-V2`), chroma-similarity soft targets, encoder onset head, and musical augmentations (bar-aligned phrase cropping + sparse ornament dropout). `EquiHarm-AR-V2` improves +1.54 pp Root over `EquiHarm-AR v1` and achieves best harmonic rhythm (`HR F1 = 0.7244`) and transition grammar (`JSD2 = 0.0546`).
- [x] Music-aware **Root-Marginal Confidence Unmasking** + **Confidence-Guided Re-Masking** (+1.04 pp Root zero-cost inference gain).
- [x] Dual-paradigm **Hybrid `M4 + AR-V2` Equivariant Ensemble** achieves **0.4427 Root / 0.4058 MajMin / 0.3437 Exact26 / 0.6525 Chroma F1 / 0.4186 Bass / 0.6973 HR F1 / 0.8795 CTnCTR / 0.7131 Key Tonic** on all 2,493 blind TEST songs with **100.00% exact transposition consistency** (`F.mid` vs `F_C.mid`).

### Stage 3 — Voice-Leading Renderer & Interactive A/B Showcase [DONE]
- [x] DP minimum-voice-leading piano/bass renderer (`harmonizer/voicing.py`) respecting predicted inversions and melody register.
- [x] Production CLIs (`scripts/harmonize_structured.py`, `scripts/harmonize_equiharm.py`, `python -m arranger`) + offline Web Audio A/B comparison page (`docs/demo/index.html`) and Chinese interactive explainer (`docs/index.html`).

### Stage 4 — Single-Pass Structured Global Decoding & Lightweight CPU Arranger [DONE]
- [x] `EquiHarm-Structured` (9.74M 3-seed ensemble, `harmonizer/models/equiharm_structured.py` + `harmonizer/structured_decode.py`): single fully-masked forward pass + explicit chord-change head + auxiliary root supervision + global Viterbi decoding with TRAIN-fitted relative transition/key priors and compound-meter (`6/8`) timebase handling (`harmonizer/timebase.py`). Achieves **44.89% Root / 35.22% Exact26 / 66.13% Chroma F1 / 65.55% Actual Change F1** under unified timebase evaluation (~1/4 the parameters of EquiHarm Hybrid v2).
- [x] Lightweight CPU-first `arranger` (`Adaptive`, 4.75M, ~10–20 ms/song) and full capacity-scaling study (`experiments/results/capacity-study/REPORT.md`).

---

## Remaining Milestones Before Submission (Target: Jan–Mar 2027)

### Milestone A — Held-Out-Keys Zero-Shot Equivariance Stress Test (Priority: P0, ~1 day)
- [ ] Hold out 3–4 keys (e.g., F#, Db, Ab, B) from Hooktheory TRAIN (`~20%` of keys unseen during training).
- [ ] Train `BiEnc-AR` (without/with partial augmentation) vs `EquiHarm-Masked` / `EquiHarm-AR` on the key-restricted split.
- [ ] Evaluate separately on seen keys vs unseen held-out keys. **Expected headline result:** non-equivariant baseline degrades sharply on held-out keys while `EquiHarm` maintains **0.00 pp degradation** by exact symmetry.

### Milestone B — External Published Baselines & Multi-Seed Statistics (Priority: P0, ~1 week)
- [ ] Reimplement / run 2–3 established harmonization baselines on the **exact same 2,493-song Hooktheory TEST split**:
  1. **MTHarmonizer** (Yeh et al., ISMIR 2021 — BiLSTM + melody-chord fit metrics);
  2. **BiLSTM-CRF** (classic structured sequence baseline);
  3. **Standard Seq2Seq / Encoder-Decoder Transformer** (matched parameter count to `EquiHarm` and to `BiEnc-AR`).
- [ ] Run 3 random seeds for core single-model comparisons (`BiEnc-AR`, `EquiHarm-AR-V2`, `EquiHarm-Masked`) and compute paired bootstrap 95% confidence intervals and Wilcoxon signed-rank p-values on per-song TEST metrics.

### Milestone C — Cross-Dataset Zero-Shot Generalization (Priority: P1, ~2 days)
- [ ] Evaluate frozen Hooktheory-trained models zero-shot on **POP909** (lead-sheet melody + chords) and/or **Wikifonia** to demonstrate out-of-domain robustness across genres and annotation conventions.

### Milestone D — Double-Blind Human Listening Study (Priority: P0 for ISMIR/TASLP, ~2 weeks)
- [ ] Adapt `docs/demo/index.html` into an anonymous within-subject listening survey (20–30 listeners, stratified by musical training).
- [ ] Compare 4 systems on 12–16 randomly sampled test melodies (blindly randomized order):
  1. `Chord-GPT v1` (legacy anchor),
  2. `BiEnc-AR` (22.66M non-equivariant baseline),
  3. `EquiHarm` (`Hybrid-M4+ARV2-Equi-Ens`),
  4. Human Ground Truth (Hooktheory).
- [ ] Rate **Melody Fit**, **Harmonic Coherence**, **Voice-Leading / Bass Naturalness**, and **Overall Musical Preference** (5-point Likert + forced A/B preference); report paired Wilcoxon tests & effect sizes.

### Milestone E — Optional Multimodal Extension (Only if targeting ACM MM 2027)
- [ ] Connect an audio-to-MIDI melody transcription front end (e.g., Spotify Basic Pitch) + interactive chord-locking UI (already supported natively in `decode_masked_ensemble_batch` via `locked_chord_id` / `locked_mask`!) + FluidSynth/WebAudio accompaniment export.

---

## Execution Schedule (Dec 2026 – Apr 2027)

| Window | Deliverable |
|---|---|
| **Dec 2026** | Finalize JOSS software release (`v2.0.0`, Zenodo DOI) and submit `paper-joss.md`. Run Milestone A (Held-Out-Keys stress test). |
| **Jan 2027** | Run Milestone B (published baselines + 3-seed CIs) and Milestone C (POP909/Wikifonia zero-shot OOD). |
| **Feb 2027** | Run Milestone D (double-blind listening study) and generate publication figures/tables. |
| **Mar 2027** | Freeze `paper-ismir.md` and submit to **ISMIR 2027** (or **TISMIR** / **ACM MM 2027**). |
