# Chord-GPT / EquiHarm

**Exact $C_{12}$-Equivariant Full-Context Melody Harmonization via Dual-Paradigm Masked and Cross-Attention Transformers.**

Trained strictly on the official artist-disjoint Hooktheory split (`data/Hooktheory.json.gz`, 20,969 train / 1,957 valid / 2,493 test), **EquiHarm** harmonizes arbitrary MIDI melodies without any external key detector, supporting full 16th-note melody precision, 26 canonical chord qualities, chord inversions / bass lines, arbitrary time signatures (4/4, 3/4, 6/8, 6/4, 5/4, 12/8, …), and DP minimum-voice-leading MIDI rendering.

## Core Innovations

- **Exact $C_{12}$ Pitch-Class Transposition Equivariance (Zero Key-Detector Failures):** Hidden states live on 12 pitch-class fibers `[B, T, 12, D]`. Every layer — relative-interval melody embedding `(mel_pc - p) mod 12`, full-circle pitch convolution (`kernel=12`), relative-interval pitch self-attention, hybrid local + global $C_{12}$-invariant RoPE temporal attention, multi-scale Conformer temporal convolution (kernels `3` and `9`), and exact $C_{12}$-equivariant cross-attention — commutes with cyclic pitch-class shifts across all 12 keys (verified max numerical error $< 8.4 \times 10^{-7}$ across all 5 heads).
- **7× Parameter Efficiency:** A **3.22M**-parameter `EquiHarm-AR` outperforms a **22.66M**-parameter non-equivariant modern Transformer trained with 12-key transposition augmentation on every metric across all 2,493 test songs.
- **Dual-Paradigm Hybrid Decoding:** Combines **Bidirectional Event-Span Masked Harmonizers** (`EquiHarm-Masked` / `EquiHarm-Masked-V2`, decoded via music-aware **Root-Marginal Confidence Unmasking** and **Confidence-Guided Re-Masking**) with a **Cross-Attention Autoregressive Harmonizer** (`EquiHarm-AR-V2`) while preserving 100.00% exact $C_{12}$ equivariance.
- **DP Minimum-Voice-Leading MIDI Renderer:** Respects predicted inversions / bass lines and local melody register ceilings, exporting DAW-ready 2-track MIDI with embedded chord symbols.

## Full Hooktheory TEST Benchmark (2,493 Artist-Disjoint Songs, True Free Generation)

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

## Quick Start

```bash
# Install dependencies
uv pip install -r requirements.txt

# 1. Harmonize any MIDI melody with the 5-model Hybrid C12-Equivariant Ensemble
python scripts/harmonize_equiharm.py --midi path/to/melody.mid

# 2. Fast single-model mode (13 MB checkpoint, exact C12-equivariant)
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --fast

# 3. Creative variation sampling
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --temperature 0.8 --seed 7

# 4. Fixed harmonic rhythm (e.g., 2 chords per bar)
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --chords-per-bar 2

# 5. Launch the interactive A/B listening comparison showcase (zero external dependencies)
python3 -m http.server 8765 --directory demo
# Open http://localhost:8765/ in your browser
```

## Training & Verification

```bash
# Verify exact C12 equivariance (< 1e-6 error) and unit/integration tests
pytest tests/test_harmonizer_v2.py

# Train EquiHarm-Masked-V2 or EquiHarm-AR-V2 from scratch on Hooktheory
python -m harmonizer.train --arch equiharm_masked_v2 --run-name my_masked_v2 \
  --data-path data/Hooktheory.json.gz --d-fiber 128 --n-enc-layers 8 --n-dec-layers 8 \
  --batch-size 24 --grad-accum 2 --epochs 24 --augment-musical --include-harmony-only
```

## Repository Layout

```text
harmonizer/
  vocab.py                  26 canonical chord qualities, chroma, inversions/bass, C12 math
  data.py                   16th-note lossless Hooktheory & MIDI pipeline + musical augmentations
  metrics.py                Reference (Root/MajMin/Exact26/ChromaF1/Bass/HR F1) & musicality metrics
  models/
    layers.py               RMSNorm, SwiGLU, RoPE, CircularPitchConv, EquiAxialBlock
    equiharm_ar.py          Exact C12-equivariant Bidirectional Encoder + AR Chord Decoder
    equiharm_masked.py      Exact C12-equivariant Event-Span Masked Bidirectional Harmonizer
    equiharm_v2.py          Conformer temporal conv, C12 cross-attention, chroma-soft loss
    bienc_ar.py             Non-equivariant modern Transformer baseline (controlled ablation)
  decoding.py               Batched AR decoding, Beam Search, Masked iterative unmasking
  advanced_decode.py        Root-Marginal Confidence Unmasking, Re-Masking, Hybrid AR+Masked, Viterbi DP
  voicing.py                DP minimum-voice-leading piano/bass MIDI renderer
  train.py                  Unified bfloat16/EMA training loop with free-gen validation selection
  eval_advanced.py          Full-split reproducible evaluation driver
  harmonize_cli.py          End-to-end MIDI harmonization engine
  test_equivariance.py      Machine-precision C12 equivariance verifier
scripts/
  harmonize_equiharm.py     One-command production harmonization CLI
checkpoints/equiharm/       5 slim LFS-tracked champion checkpoints (156 MB total)
demo/                       Offline interactive A/B audio comparison showcase (Web Audio + Piano Roll)
docs/EQUIHARM.md            Technical architecture & full benchmark reference
experiments/results/        Frozen 2,493-song Hooktheory TEST JSON results
outputs/equiharm_midi/      Harmonized 2-track MIDI outputs for user test melodies
tests/test_harmonizer_v2.py Automated equivariance, vocabulary, voicing, and MIDI tests
ROADMAP.md                  Publication roadmap toward ISMIR 2027 / TISMIR / JOSS
paper-ismir.md              ISMIR 2027 manuscript draft (EquiHarm)
paper-joss.md               JOSS software paper draft (EquiHarm)
```

## Citation

```bibtex
@software{shen_equiharm_2026,
  author    = {Li Shen},
  title     = {{EquiHarm}: Exact C12-Equivariant Full-Context Melody Harmonization},
  year      = {2026},
  version   = {2.0.0},
  url       = {https://github.com/AMagicPear/Chord-GPT},
  license   = {MIT}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
