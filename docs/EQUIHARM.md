# EquiHarm: Exact C12-Equivariant Full-Context Melody Harmonizer

EquiHarm is the next-generation melody harmonization engine in this repository, trained strictly on the artist-disjoint official Hooktheory (`data/Hooktheory.json.gz`) split (20,969 train / 1,957 valid / 2,493 test).

## Key Architectural Innovations

1. **Exact $C_{12}$ Pitch-Class Transposition Equivariance (No External Key Detector)**
   - Hidden states live on 12 pitch-class fibers `[B, T, 12, D]`.
   - Every layer — relative-interval melody embedding `(mel_pc - p) mod 12`, Circular Pitch Convolution (`kernel=12`), Relative-Interval Pitch Self-Attention, Hybrid Local + Global $C_{12}$-Invariant RoPE Temporal Attention, Multi-Scale Temporal Conformer Convolution (parallel kernels `3` and `9`), Exact $C_{12}$-Equivariant Cross-Attention, and shared SwiGLU — commutes with cyclic pitch-class transposition.
   - Verified across all 12 transpositions and all 5 prediction heads (harmonic rhythm action, 312 root×quality, conditional bass/inversion, 12-dim chord chroma, 84-way local key+mode) with max error $< 8.4 \times 10^{-7}$.
   - Eliminates the legacy Krumhansl-Schmuckler key-detection failure mode (48.3% exact tonic accuracy) and guarantees 100.00% identical relative harmonizations across all 12 keys.

2. **Lossless 16th-Note Representation, Inversions & Arbitrary Meters**
   - Full 16th-note melody encoding (onset, sustain, transposition-invariant centered octave, log-duration, previous/next melodic contour intervals, phrase boundaries, and Fourier bar/phrase phase supporting 4/4, 3/4, 6/8, 6/4, 5/4, 12/8, etc.).
   - 26 canonical chord qualities (98.7% exact Hooktheory coverage) with chroma-similarity parent fallback + conditional bass pitch-class head for inversions/slash chords (`G/B`, `Am/G`, etc.) + music-theory chroma-similarity soft targets.

3. **Dual-Paradigm Hybrid Ensemble (`EquiHarm-Masked` + `EquiHarm-AR-V2`)**
   - **Bidirectional Masked Harmonizers (`EquiHarm-Masked` / `EquiHarm-Masked-V2`)**: trained with chord-event span masking (preventing adjacent held-frame leakage), decoded with music-aware **Root-Marginal Confidence Unmasking** and **Confidence-Guided Re-Masking** so high-confidence harmonic pillars and cadences anchor first.
   - **Cross-Attention Autoregressive Harmonizer (`EquiHarm-AR-V2`)**: decoder layers dynamically re-query the full bidirectional melody memory conditioned on previously generated chords, delivering strong sequential grammar (`JSD2 = 0.0546`) and harmonic rhythm (`HR F1 = 0.7244`).
   - **Hybrid Fusion (`Hybrid-M4+ARV2-Equi-Ens`)**: combines 4 complementary Masked models with `EquiHarm-AR-V2` while preserving 100% exact $C_{12}$ equivariance.

4. **Optimal DP Minimum-Voice-Leading MIDI Renderer**
   - `harmonizer/voicing.py` solves globally minimum-motion piano voicings via Viterbi DP respecting predicted bass/inversions while staying cleanly below the local melody register, embedding chord symbols into DAW-ready 2-track MIDI.

## Full Hooktheory TEST Benchmark (2,493 Artist-Disjoint Songs, True Free Generation)

All metrics evaluated against exact 16th-note Hooktheory ground truth with zero teacher forcing. Raw JSONs live in `experiments/results/equiharm_test_full/`.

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

## Usage

```bash
# Full 5-model Hybrid C12-Equivariant Ensemble (highest quality)
python scripts/harmonize_equiharm.py --midi path/to/melody.mid

# Fast single-model mode (13 MB checkpoint, exact C12-equivariant)
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --fast

# Creative sampling variations
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --temperature 0.8 --seed 7

# Fixed harmonic rhythm (e.g. 2 chords per bar)
python scripts/harmonize_equiharm.py --midi path/to/melody.mid --chords-per-bar 2
```
