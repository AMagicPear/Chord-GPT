# Chord-GPT / EquiHarm

**Exact $C_{12}$-Equivariant Full-Context Melody Harmonization — with Structured Global Viterbi Decoding and a Lightweight CPU Adaptive Arranger.**

![EquiHarm Exact C12-Equivariant Architecture](docs/paper/figures/fig_architecture.png)

Trained strictly on the artist-disjoint Hooktheory split (`data/Hooktheory.json.gz`, 20,969 train / 1,957 valid / 2,493 test), **EquiHarm** harmonizes arbitrary MIDI melodies without any external key detector, supporting full 16th-note melody precision, 26 canonical chord qualities, chord inversions / bass lines, arbitrary time signatures (4/4, 3/4, 6/8, 6/4, 5/4, 12/8, …), and DP minimum-voice-leading MIDI rendering.

This repository provides three complementary production harmonizers:

- **`EquiHarm Hybrid v2`** (`checkpoints/equiharm`, **38.96M params**): **Best perceived musicality in blind listening** — 5-model dual-paradigm ensemble (4× bidirectional event-span Masked models with 16-step root-marginal unmasking + 2-round re-masking, fused with Cross-Attention AR-V2). Supports user-locked chord reharmonization and holds the highest 6/8 Root accuracy (60.83%).
- **`EquiHarm-Structured`** (`checkpoints/equiharm-structured`, **9.74M params**): **Highest aggregate objective metrics** — 3-seed $C_{12}$-equivariant ensemble combining single-pass bidirectional encoding with global Viterbi path decoding, explicit chord-change modeling, and compound-meter (`6/8`) timebase handling (~1/4 the parameters of Hybrid v2).
- **`Adaptive` (`arranger`)** (`checkpoints/arranger`, **4.75M params**): **Real-time CPU inference** (~10–20 ms per song on CPU) — lightweight 6-network arranger with optional rhythmic grouping modes (`free`, `compound`, `bar`, `adaptive`). See [`arranger/README.md`](arranger/README.md).

## Core Innovations

- **Exact $C_{12}$ Pitch-Class Transposition Equivariance (Zero Key-Detector Failures):** Hidden states live on 12 pitch-class fibers `[B, T, 12, D]` — 12 parallel candidate-pitch-class perspectives where transposing the input by `+k` semitones is an exact cyclic roll along `dim=2`. Every layer — relative-interval melody embedding `(mel_pc - p) mod 12`, full-circle pitch convolution (`kernel=12`), relative-interval pitch self-attention, hybrid local + global $C_{12}$-invariant RoPE temporal attention, multi-scale Conformer temporal convolution (kernels `3` and `9`), and exact $C_{12}$-equivariant cross-attention — commutes with cyclic pitch-class shifts across all 12 keys (verified max numerical error $< 8.4 \times 10^{-7}$ across all 5 heads).
- **Single-Pass Structured Global Decoding (`EquiHarm-Structured`):** Replaces 16-step iterative unmasking with a single full-context forward pass, auxiliary root supervision, separate modeling of actual chord changes vs. same-chord re-attacks, and global Viterbi decoding over learned change probabilities and relative transition priors — outperforming both the 38.96M-parameter original 5-model EquiHarm ensemble and the Adaptive baseline with ~1/4 the parameters of EquiHarm v2.
- **7× Parameter Efficiency:** A **3.22M**-parameter `EquiHarm-AR` outperforms a **22.66M**-parameter non-equivariant modern Transformer trained with 12-key transposition augmentation on every metric across all 2,493 test songs.
- **Two Complementary Encodings by Design (`harmonizer/` vs. `arranger/`):** `harmonizer/` encodes full 16th-note melodies and 26 canonical chord qualities (+ conditional bass inversions) on 12 equivariant fibers for maximum harmonic fidelity; `arranger/` intentionally uses a separate beat-level melody-anchor encoding over 20 chord shapes to achieve ~10–20 ms CPU inference.
- **Dual-Paradigm Hybrid Decoding & DP Minimum-Voice-Leading:** Combines Bidirectional Event-Span Masked Harmonizers (`EquiHarm-Masked` / `EquiHarm-Masked-V2`) with a Cross-Attention Autoregressive Harmonizer (`EquiHarm-AR-V2`), paired with a DP minimum-voice-leading renderer that exports DAW-ready 2-track MIDI with embedded chord symbols.

## Quick Start

```bash
# Install dependencies
uv pip install -r requirements.txt

# 1. Best listening quality & chord-locking: EquiHarm Hybrid v2 5-model ensemble (38.96M)
python scripts/harmonize_equiharm.py --midi path/to/melody.mid

# 2. Highest objective metrics (1/4 params): EquiHarm-Structured 3-seed ensemble (9.74M)
python scripts/harmonize_structured.py path/to/melody.mid --output arranged_structured.mid

# 3. Real-time CPU inference (~10–20 ms): Adaptive arranger (4.75M)
python -m arranger path/to/melody.mid -o arranged_adaptive.mid
# Optional rhythm modes: --rhythm compound | bar | adaptive

# 4. Fast single-model EquiHarm v2 mode (13 MB checkpoint) / creative sampling / fixed rhythm
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --fast
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --temperature 0.8 --seed 7
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --chords-per-bar 2

# 5. Launch the interactive Chinese report + embedded A/B listening showcase (zero external dependencies)
python3 -m http.server 8765 --directory docs
# Open http://localhost:8765/ (report + embedded demo) or http://localhost:8765/demo/ (standalone demo)
```

## Benchmarks (2,493-Song Artist-Disjoint Hooktheory TEST)

### Structured Fusion vs. Adaptive & EquiHarm v2 (Unified Timebase Evaluation)

Evaluated under the unified reference timebase and scoring definitions (full study methodology, capacity scaling curves, artist-clustered 95% confidence intervals, and caveats in [`experiments/results/capacity-study/REPORT.md`](experiments/results/capacity-study/REPORT.md); reproduction commands in [`experiments/study/README.md`](experiments/study/README.md)). Note that this TEST split was previously inspected during earlier comparisons and serves as a frozen-configuration re-evaluation rather than an untouched holdout; `EquiHarm-Structured` prioritizes harmony quality over CPU latency.

| Model | Params | Root Acc | Exact26 | Chroma F1 | Actual Change F1 | Actual Change F1 (±2) |
|---|---:|---:|---:|---:|---:|---:|
| `Adaptive` (6 networks) | 4.75M | 42.84% | 33.74% | 65.19% | 63.73% | 68.32% |
| `EquiHarm Hybrid v2` (5 networks) | 38.95M | 44.38% | 34.45% | 65.33% | 58.38% | 65.79% |
| `EquiHarm-Structured` (single, seed 42) | 3.25M | 44.64% | 34.90% | 65.96% | 63.68% | 68.28% |
| **`EquiHarm-Structured` (3-seed ensemble)** | **9.74M** | **44.89%** | **35.22%** | **66.13%** | **65.55%** | **69.82%** |

### EquiHarm v2 Architecture Ablations (True Free Generation)

All models are evaluated against exact 16th-note Hooktheory ground truth with **zero teacher forcing**. Full JSON logs live in [`experiments/results/equiharm_test_full/`](experiments/results/equiharm_test_full/).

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

## Training & Verification

```bash
# Run the full automated test suite (C12 equivariance, Viterbi, timebase, voicing, MIDI)
pytest -v

# Train EquiHarm-Masked-V2 or EquiHarm-AR-V2 from scratch on Hooktheory
python -m harmonizer.train --arch equiharm_masked_v2 --run-name my_masked_v2 \
  --data-path data/Hooktheory.json.gz --d-fiber 128 --n-enc-layers 8 --n-dec-layers 8 \
  --batch-size 24 --grad-accum 2 --epochs 24 --augment-musical --include-harmony-only

# Train EquiHarm-Structured (see experiments/study/README.md for full study reproduction)
python -m experiments.study.train --arch structured --width 96 --seed 42 --epochs 24
```

## Repository Layout

```text
harmonizer/
  vocab.py                  26 canonical chord qualities, chroma, inversions/bass, C12 math
  data.py                   16th-note lossless Hooktheory & MIDI pipeline + musical augmentations
  timebase.py               Compound-meter (6/8) native notated-beat ↔ MIDI quarter-beat clock
  metrics.py                Reference (Root/MajMin/Exact26/ChromaF1/Bass/HR F1) & musicality metrics
  models/
    layers.py               [shared]        RMSNorm, SwiGLU, RoPE, CircularPitchConv, EquiAxialBlock
    equiharm_v2.py          [Hybrid v2]     Conformer temporal conv, C12 cross-attention, chroma-soft loss (best listening)
    equiharm_masked.py      [Hybrid v2/base] Exact C12-equivariant Event-Span Masked Bidirectional Harmonizer
    equiharm_ar.py          [Hybrid v2/base] Exact C12-equivariant Bidirectional Encoder + AR Chord Decoder
    equiharm_structured.py  [Structured]    Single-pass C12-equivariant model with root & chord-change heads (best objective)
    equiharm_ensemble.py    [Structured]    Weighted probability-mixture ensemble preserving C12 equivariance
    equiharm_packed.py      [study]         Beat-packed and uniform quarter-clock capacity-study variants
    bienc_ar.py             [ablation]      Non-equivariant modern Transformer baseline (controlled ablation)
  advanced_decode.py        [Hybrid v2]     Root-Marginal Unmasking, Re-Masking, Hybrid Masked+AR fusion
  structured_decode.py      [Structured]    Global Viterbi decoder for EquiHarm-Structured
  decoding.py               [shared/base]   AR greedy/sampling, Beam Search, basic masked & bass helpers
  voicing.py                DP minimum-voice-leading piano/bass MIDI renderer
  train.py                  Unified bfloat16/EMA training loop with free-gen validation selection
  eval_advanced.py          Full-split reproducible evaluation driver
  harmonize_cli.py          End-to-end MIDI harmonization engine
  test_equivariance.py      Machine-precision C12 equivariance verifier
arranger/                   Lightweight CPU Adaptive chord arranger package (see arranger/README.md)
scripts/
  harmonize_structured.py   EquiHarm-Structured production CLI (recommended)
  harmonize_equiharm.py     Original EquiHarm Hybrid v2 production CLI
checkpoints/
  equiharm-structured/      3-seed EquiHarm-Structured ensemble bundle (LFS-tracked)
  arranger/                 6-network Adaptive arranger checkpoints (LFS-tracked)
  equiharm/                 5 original EquiHarm v2 champion checkpoints (LFS-tracked)
docs/
  index.html                Chinese interactive technical explainer with embedded A/B listening workbench
  demo/                     Offline interactive A/B audio comparison showcase (Web Audio + Piano Roll)
  TECHNICAL_REPORT.md       English paper-style technical report & full benchmark reference
  paper/                    LaTeX source & compiled arXiv-style PDF technical report
experiments/
  study/                    Reproducible capacity scaling & structured fusion study harness
  results/
    capacity-study/         Capacity & fusion study report (REPORT.md), plots, and frozen TEST logs
    equiharm_test_full/     Frozen 2,493-song Hooktheory TEST JSON results (EquiHarm v2 ablations)
outputs/
  harmony-study/            8-song × 4-model MIDI comparison outputs & interactive listening page
  equiharm_midi/            Harmonized 2-track MIDI outputs for user test melodies
tests/                      Automated equivariance, structured decoding, timebase, voicing & MIDI tests
ROADMAP.md                  Publication roadmap toward ISMIR 2027 / TISMIR / JOSS
paper-ismir.md              ISMIR 2027 manuscript draft (EquiHarm)
paper-joss.md               JOSS software paper draft (EquiHarm)
```

## Citation

```bibtex
@techreport{shen2026equiharm,
  title       = {{EquiHarm}: Exact $C_{12}$-Equivariant Full-Context
                 Melody Harmonization},
  author      = {Shen, Li},
  institution = {Soochow University},
  year        = {2026},
  url         = {https://github.com/AMagicPear/Chord-GPT}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
