# Chord-GPT

A small GPT-style Transformer that learns chord progressions from
**Hooktheory's sheetsage** dataset (~21K pop songs) and harmonises user
melodies in a detected or manually specified musical key.

> **New (EquiHarm v2):** An exact $C_{12}$-equivariant full-context melody
> harmonizer (`harmonizer/`, `scripts/harmonize_equiharm.py`) is now available
> with zero external key-detector dependency, inversion/bass prediction,
> arbitrary meters (4/4, 3/4, 6/8, etc.), DP voice-leading MIDI rendering, and
> an interactive A/B audio showcase (`demo/index.html`). On the full 2,493-song
> Hooktheory test split (true free generation), `Hybrid-M4+ARV2-Equi-Ens`
> reaches **0.4427 Root ACC / 0.4058 MajMin / 0.6525 Chroma F1 / 0.6973 HR F1**
> (vs v1's 0.2698 / 0.1724 / 0.4782 / 0.3740 with K-S key detection). See
> [`docs/EQUIHARM.md`](docs/EQUIHARM.md) for full details and benchmarks.

> **Status (v1):** the `tonnetz-embedding` work has been merged into `main` and is
> the default branch. Chord tokens are positions in the Tonnetz lattice.
> See [`docs/TONNETZ_DESIGN.md`](docs/TONNETZ_DESIGN.md) for the design
> rationale and [`ROADMAP.md`](ROADMAP.md) for the rollout plan. The
> chromatic-pitch model is retained as an `Absolute baseline` checkpoint
> for ablation only.

## Why Tonnetz

The classic chord-encoding formula `token = root_pitch_class * 95 + interval_code`
spreads chords across a 12×95 grid where the 12 root values are ordered by
*chromatic pitch*, not by *harmonic function*. The model has to learn 12
separate function tables ("I in C major", "I in D major", …) when in
reality those are the same chord.

Tonnetz encodes chords as positions in a 2D lattice:

```text
  +C: up a major third
  +F: up a perfect fifth

  C major     → (F=0,  C=−1)
  G major (V) → (F=+1, C=−1)
  F major (IV)→ (F=−1, C=−1)
  A minor (vi)→ (F=+1, C=0)
```

The current model uses these coordinates to assign tonic-relative chord
IDs. The main established inductive bias is key invariance: transposition
is handled by adding the user's detected tonic at the boundary. A flat
`nn.Embedding` does not itself preserve numeric token distance, so claims
about a learned Tonnetz geometry require a factorised-embedding ablation.

## Architecture

```mermaid
flowchart TB
    A[Input MIDI melody<br/>absolute MIDI pitches<br/>any key] --> B[Krumhansl-Schmuckler<br/>key detector]
    B -->|tonic, mode| C[Subtract tonic<br/>relative pitch conversion]
    C --> D[Frame-aligned sequence<br/>BOS<br/>mel<br/>chord<br/>mel<br/>chord<br/>...<br/>BAR<br/>...<br/>EOS]

    D --> E[ChordGPT<br/>4-layer · 4-head · 128-dim<br/>~1M params]
    E -->|predict each chord position<br/>autoregressively| F[Chord tokens<br/>Tonnetz positions<br/>F: 13 positions<br/>C: 5 positions<br/>Q: 16 qualities]

    F --> G[Decode → relative root<br/>+ quality<br/>musicpy chord]
    G -->|add detected tonic| H[2-track MIDI output<br/>melody + chord progression<br/>in user's actual key]

    classDef ext fill:#f5e6c8,stroke:#b58900,color:#073642
    classDef model fill:#c8dafa,stroke:#268bd2,color:#073642
    classDef out fill:#d8f5c8,stroke:#859900,color:#073642
    class A,H out
    class B,C,D,G ext
    class E,F model
```

## Quick start

```bash
# install
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

# (optional) train from scratch on Hooktheory
python -m src.train --data-kind unified --steps 8000 \
    --n-layer 4 --n-head 4 --n-embd 128 --batch-size 32 \
    --block-size 256 --patience 5

# inspect the planned Stage 1 melody-frame x chord-representation matrix
# (writes metadata and cache namespaces only; it does not train a model)
python -m src.representation_matrix --output /tmp/chord-gpt-stage1-matrix.json

# harmonise a MIDI melody (defaults: temp=1.0, top-k=40, num-bars=auto)
python scripts/harmonize.py --midi path/to/melody.mid

# 30-second tour from this repo's own bundled example:
bash examples/reproduce.sh

# Re-derive every paper figure from the released checkpoints:
#   experiments/scripts/02–09 → training and headline evaluation
#   experiments/figures/10–21 → figures and additional analyses
# Each script is a single-file uv-runnable command — see the docstring
# of each script for its exact uv invocation.
```

## Headline results

All numbers from `experiments/results/PAPER_RESULTS.md` (full reproducibility
commands in that file).

| Metric                              | Value     |
|:------------------------------------|----------:|
| Full test exact chord ACC           | **0.9403** |
| Full test root ACC                  | **0.9479** |
| Ablation: Tonnetz vs absolute exact | **+0.97 pp** |
| Ablation: Tonnetz vs absolute root  | **+1.00 pp** |
| Free-gen root ACC (relative / absolute pipeline) | **0.3226 / 0.1863** (+13.64 pp) |
| Diversity: distinct-1 / self-BLEU-2 | 0.059 / 0.30 |
| Melody-only key detection ACC       | 0.483 (exact) / 0.600 (±3 semitone) |
| Best val loss (Tonnetz model)       | 0.2586 (8K steps) |
| Best val loss (absolute baseline)   | 0.3242 (8K steps) |

The free-generation comparison was rerun with protocol v2: each model
receives melody and chord placeholders in the vocabulary used during its
own training. Earlier repository versions incorrectly fed Tonnetz-relative
inputs to the absolute model and reported 0.0933 absolute accuracy. The
task-grounded CMF/VL and transition statistics are being regenerated after
the same audit and are not currently headline claims.

## Repo layout

```text
src/
  tonnetz.py          (F, C, Q) coordinate math + token encoding
  key_detector.py     Krumhansl-Schmuckler algorithm
  chord_vocab.py      Tonnetz-based chord vocab (encode/decode)
  chord_representations.py  Versioned legacy hash and compact root-frame codecs
  sequence_builder.py  Explicit melody-frame/chord-codec sequence builder
  representation_matrix.py  Stage 1 2x2 manifest and cache isolation helpers
  melody_parser.py    Relative-pitch frame-aligned sequence builder
  dataset.py          Hooktheory loader with tonic extraction
  model.py            minGPT-style ChordGPT (vocab-agnostic)
  train.py            Training loop with cosine LR + early stopping
scripts/
  prepare_dataset.py    Hooktheory downloader/extractor
  evaluate.py           Model evaluator (--mode lm|harmonize)
  harmonize.py          CLI: MIDI melody → 2-track MIDI melody+chord
tests/
  test_tonnetz.py             13 tests on coordinate math
  test_key_detector.py        19 tests on K-S algorithm
  test_melody_parser.py       24 tests on relative-pitch parsing
  test_chord_vocab.py          8 tests on chord encode/decode
  test_model.py                5 tests on forward/backward/generate
docs/
  TONNETZ_DESIGN.md    Tonnetz-encoding design document
experiments/
  README.md            Experiment suite overview
  scripts/             02_train_absolute_baseline
                       03_ablation_eval · 04_voice_leading · 05_diversity
                       06_key_detection_eval · 07_free_generation_eval
                       08_standard_metrics · 09_free_gen_ablation
                       (eight headline-evaluation scripts that re-derive
                        every paper table from the released checkpoints)
  figures/             10_plot_loss_curves
                       11_plot_tonnetz_grid
                       12_plot_voice_leading
                       13_plot_pipeline
                       14_plot_architecture
                       15_plot_chord_transitions
                       16_tonnetz_animation        (Manim MP4)
                       17_chord_transition_stats   (bootstrap CIs, JSD)
                       18_chord_transition_temperature
                       19_chord_transition_quality   (per-position NLL)
                       20_voice_leading_vs_temperature
                       21_chord_melody_fit         (task-grounded CMF)
                       (twelve paper-figure scripts that produce all
                        PNG/SVG/MP4 deliverables from JSON results)
  results/             Per-experiment JSON + figure outputs
  PAPER_RESULTS.md     Aggregated tables for the JOSS submission
examples/
  README.md            End-to-end demo walkthrough (two bundled examples)
  input_melody.mid     Example 1 input — 8-bar F-major melody
  output_harmonized.mid   Example 1 output — 2-track MIDI (melody + chords)
  second_melody.mid    Example 2 input — 8-bar C-major melody
  second_harmonized.mid   Example 2 output — 2-track MIDI (melody + chords)
  reproduce.py         CLI wrapper that re-runs the demo
  reproduce.sh         One-shot `bash examples/reproduce.sh`
checkpoints/
  best_unified.pt          Tonnetz model, val_loss 0.2586 (LFS-tracked)
  best_absolute_unified.pt Absolute baseline, val_loss 0.3242 (LFS-tracked)
```

## What's different from the chromatic baseline

The repo ships two checkpoints trained with the same Transformer
hyperparameters. The compared pipelines differ in both melody reference
frame and chord vocabulary, so this is a relative-vs-absolute pipeline
comparison rather than a chord-token-only ablation. The "absolute"
baseline uses the classic `root_pitch_class * 95 + interval_code`
tokenisation (vocabulary 1,205) and is the comparison condition for
the ablation in `paper-ismir.md` §4.4 and the headline results above.
The Tonnetz model is the default and is what
`scripts/harmonize.py` loads by default.

| Aspect                        | Absolute baseline                | Tonnetz (default)                |
|:------------------------------|:---------------------------------|:---------------------------------|
| Pitch space                   | absolute MIDI                    | relative to song tonic           |
| Chord token                   | `root_pitch * 95 + quality` (1,205) | Tonnetz (F, C, Q) (1,040)         |
| Key detection at inference    | none                             | Krumhansl-Schmuckler             |
| Output key                    | arbitrary / wrong                | user's actual key                |
| Best val loss (8K steps)      | 0.3242                           | **0.2586**                       |
| Test root ACC (full, teacher-forcing) | 0.9379                    | **0.9479**                       |
| Free-generation root ACC (300 songs) | 0.1863                    | **0.3226** (+13.64 pp)           |

## Limitations

- **Quality bucketing**: 16 buckets cover the common chord shapes;
  rare shapes fall back to `"other"`.
- **Key detection**: K-S is a 1986 algorithm. It works for clear cases
  but can be fooled by very short melodies or modal mixture. Error
  histogram peaks at distance 5 (perfect-fourth rotation, see
  `experiments/results/key_detection_eval.json`).
- **Single key per song**: no support for modulation mid-song yet.
- **Inference range**: 5-octave melody window (-2 to +2 octaves from
  tonic) and 13-fifth Tonnetz range (-6 to +6 from tonic). Extreme
  progressions clamp to the boundary.
- **Concrete harmonic gaps** (revealed by the task-grounded
  evaluation): the model over-uses V → ii and under-uses the
  plagal cadence (IV → I), the Mixolydian ♭VII → I, and the
  modal-mixture moves I → ♭VI / I → ♭VII. See
  `paper-ismir.md` §4.3 (heatmap analysis) and §4.4
  (task-grounded evaluation) for the full analysis.

## Citation

If you use Chord-GPT in academic work, please cite the software:

```bibtex
@software{shen_chordgpt_2025,
  author    = {Shen, Perry},
  title     = {{Chord-GPT}: A Tonnetz-relative melody-to-chord harmoniser},
  year      = {2025},
  version   = {0.3.0},
  url       = {https://github.com/AMagicPear/Chord-GPT},
  license   = {MIT}
}
```

A `CITATION.cff` is provided at the repo root for GitHub's automatic
citation-parsing feature.

## References

- Krumhansl, C. L., & Kessler, E. J. (1986). *A Theory of Tonal
  Hierarchies in Music.* *Psychological Review*, 93(2), 147–160.
- Cohn, R. (1997). *Neo-Riemannian Operations, Parsimonious Trigrams,
  and Their Tonnetz Representations.*
- Hooktheory dataset (sheetsage): https://github.com/chrisdonahue/sheetsage

## License

MIT — see [`LICENSE`](LICENSE).
