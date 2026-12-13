---
title: 'EquiHarm: An Exact C12-Equivariant Full-Context Melody Harmonization Toolkit'
tags:
  - Python
  - PyTorch
  - music information retrieval
  - melody harmonization
  - equivariant neural networks
  - symbolic music
authors:
  - name: Li Shen
    orcid: 0009-0003-8626-5885
    affiliation: 1
affiliations:
  - name: School of Computer Science & Technology, Soochow University, Suzhou, China
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

`EquiHarm` (the v2 architecture of the `Chord-GPT` repository) is an open-source PyTorch software package for symbolic melody-to-chord harmonization trained on the Hooktheory lead-sheet dataset [@donahue2022sheetsage]. Unlike earlier harmonizers that depend on error-prone external key detectors or fixed-beat causal Transformers, `EquiHarm` operates directly on full 16th-note melodies across arbitrary time signatures (`4/4`, `3/4`, `6/8`, `6/4`, `5/4`, `12/8`, etc.) using **exact $C_{12}$ pitch-class transposition equivariant Axial Conformer-Transformers**.

The repository ships as a self-contained research and production toolkit providing:

1. **Exact $C_{12}$-Equivariant Model Family (`harmonizer/models/`):** Reusable PyTorch implementations of `CircularPitchConv`, `EquivariantPitchAttention`, hybrid local/global $C_{12}$-invariant RoPE `EquivariantTemporalAttention`, multi-scale `EquivariantTemporalConv`, `EquivariantCrossAttention`, `EquiHarmAR`, `EquiHarmMasked`, `EquiHarmARV2`, `EquiHarmMaskedV2`, and a matched non-equivariant `BiEncAR` baseline.
2. **Lossless 16th-Note Data & Evaluation Suite (`harmonizer/data.py`, `harmonizer/vocab.py`, `harmonizer/metrics.py`):** 26 canonical chord qualities (98.7% exact Hooktheory coverage) with inversion/bass tracking, exact chroma, local key/mode supervision, and true free-generation evaluation across reference and musicality metrics (Root, MajMin, Exact-26, Chroma F1, Bass/Inversion ACC, Harmonic Rhythm F1, CTnCTR, PCS, MCTD, CHE, CC, CTD, and root-motion JSD).
3. **Dual-Paradigm Inference & DP Voice-Leading Renderer (`harmonizer/decoding.py`, `harmonizer/advanced_decode.py`, `harmonizer/voicing.py`):** Supports root-marginal confidence masked unmasking, confidence-guided re-masking, beam search, hybrid Masked+AR ensembling, user-locked chord constraints, and Viterbi dynamic-programming piano/bass MIDI rendering.
4. **Pre-Trained Checkpoints, CLI, Tests & Interactive A/B Demo:** Five slim LFS-tracked champion checkpoints (`checkpoints/equiharm/`), a one-command MIDI CLI (`scripts/harmonize_equiharm.py`), automated machine-precision equivariance and integration tests (`tests/test_harmonizer_v2.py`), and an offline Web Audio A/B listening showcase (`demo/index.html`).

# Statement of Need

Researchers, educators, and music-technology developers working on symbolic melody harmonization lack a clean, modern, reproducible Python codebase that simultaneously offers: (a) **exact architectural transposition equivariance** without brittle key-detection front ends; (b) **both** bidirectional masked iterative harmonization (supporting partial reharmonization and chord locking) and cross-attention autoregressive harmonization within a unified API; (c) **explicit harmonic rhythm and chord inversion/bass modeling** across non-4/4 meters; and (d) **end-to-end MIDI usability** with smooth voice-leading rendering and zero-dependency browser playback.

Existing academic repositories are frequently tied to legacy framework versions, restricted to 4/4 major/minor triads without inversions, or require external key normalization that fails on roughly half of pop melodies. `EquiHarm` fills this gap with modular, well-tested PyTorch components and reproducible full-dataset benchmarks.

# Architecture and Verification

Every equivariant layer operates on 12 pitch-class fibers $[B, T, 12, D]$ and commutes strictly with cyclic pitch-class shifts $\pi_k \in C_{12}$. Automated tests (`tests/test_harmonizer_v2.py`) verify across all 12 transpositions that all five output heads (harmonic rhythm action, 312 joint root$\times$quality logits, conditional bass logits, 12-dim chord chroma, and 84-way local key/mode) satisfy exact equivariance with maximum float32 error $< 8.4 \times 10^{-7}$.

On the complete **2,493-song artist-disjoint Hooktheory test split** under true free generation (zero teacher forcing), `EquiHarm` substantially outperforms both the legacy `Chord-GPT v1` baseline and a 7$\times$ larger 22.66M non-equivariant modern Transformer (`BiEnc-AR` trained with 12-key transposition augmentation):

- **Legacy `Chord-GPT v1` (K-S detected key):** 0.2698 Root / 0.1724 MajMin / 0.4782 Chroma F1 / 0.3740 HR F1.
- **`BiEnc-AR` (22.66M, 12-key aug):** 0.3905 Root / 0.3572 MajMin / 0.6216 Chroma F1 / 0.7195 HR F1.
- **`EquiHarm-AR v1` (3.22M, exact $C_{12}$):** 0.3973 Root / 0.3634 MajMin / 0.6264 Chroma F1 / 0.7186 HR F1.
- **`EquiHarm-Masked v1` (3.22M, exact $C_{12}$):** 0.4259 Root / 0.3895 MajMin / 0.6396 Chroma F1 / 0.4001 Bass.
- **`Hybrid-M4+ARV2-Equi-Ens` (5-model exact $C_{12}$ ensemble):** **0.4427 Root / 0.4058 MajMin / 0.3437 Exact-26 / 0.6525 Chroma F1 / 0.4186 Bass / 0.6973 HR F1 / 0.8795 CTnCTR / 0.7131 Key Tonic**.

# Usage

```bash
# Harmonize a MIDI melody using the 5-model Hybrid C12-Equivariant Ensemble
python scripts/harmonize_equiharm.py --midi examples/second_melody.mid

# Fast single-model mode (13 MB checkpoint)
python scripts/harmonize_equiharm.py --midi examples/second_melody.mid --fast

# Launch the offline A/B audio comparison showcase
python3 -m http.server 8765 --directory demo
```

# Acknowledgements

We thank the creators of the Hooktheory / SheetSage dataset [@donahue2022sheetsage] for making aligned symbolic melody-harmony annotations publicly available for research.

# References
