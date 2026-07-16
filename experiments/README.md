# Experiments

This directory contains the analysis scripts used to produce every
table and figure in `paper-joss.md` (the JOSS software paper) and
`paper-ismir.md` (the companion ISMIR research paper).

## Layout

```
experiments/
  README.md                          this file
  scripts/                           evaluation/training scripts (02-09)
  results/                           JSON outputs + figure PNGs / MP4s
  PAPER_RESULTS.md                    aggregated tables (JOSS submission)
  raw_logs/                          [gitignored] raw training logs
```

## Script numbering

The scripts are numbered in two tiers. **Scripts 02–09 are the
"headline reproducibles"** — they re-derive every number reported
in the papers from the two released checkpoints
(`checkpoints/best_unified.pt` and `checkpoints/best_absolute_unified.pt`).
**Scripts 10–21 are the "paper-figure reproducibles"** — they
produce the figures in the papers and the additional analyses
(bootstrap CIs, temperature sweeps, task-grounded evaluation,
Tonnetz visualisations).

### 02–09: Headline reproducibles

| Script | Re-derives |
|:--|:--|
| `02_train_absolute_baseline.py` | Re-trains the chromatic-pitch baseline |
| `03_ablation_eval.py`         | Teacher-forced pipeline comparison (`§4.2`) |
| `04_voice_leading.py`         | Voice-leading statistics (`§4.3`, `§4.4`) |
| `05_diversity.py`             | Diversity metrics (`§4.4`) |
| `06_key_detection_eval.py`    | Key detection accuracy (`§4.6`) |
| `07_free_generation_eval.py`  | Free-generation accuracy across temperatures (`§4.5`) |
| `08_standard_metrics.py`      | Six standard melody/chord quality metrics (`§4.3`) |
| `09_free_gen_ablation.py`     | Corrected free-generation relative vs absolute comparison (`§4.2`) |

### 10–21: Paper-figure and analysis reproducibles

| Script | Produces |
|:--|:--|
| `10_plot_loss_curves.py`              | `loss_curves.png` (loss vs step, Tonnetz vs absolute) |
| `11_plot_tonnetz_grid.py`             | `tonnetz_grid.png` (Tonnetz lattice with all chord labels) |
| `12_plot_voice_leading.py`            | `voice_leading_comparison.png` (model vs GT on four metrics) |
| `13_plot_pipeline.py`                 | `inference_pipeline.png`/`svg` (8-stage inference diagram) |
| `14_plot_architecture.py`            | `model_architecture.png`/`svg` (4-layer Transformer) |
| `15_plot_chord_transitions.py`       | `chord_transitions.png` + `chord_transitions_prob.png` (12×12 heatmaps) |
| `16_tonnetz_animation.py`            | `tonnetz_animation.mp4` (Manim key-transposition animation, 1080p60) |
| `17_chord_transition_stats.py`        | `chord_transition_stats.png` + JSON (bootstrap CIs, JSD significance) |
| `18_chord_transition_temperature.py`  | `chord_transition_temperature.png` (JSD vs T sweep, 5 temperatures) |
| `19_chord_transition_quality.py`      | `chord_quality_vs_temperature.png` (per-position NLL, exploratory) |
| `20_voice_leading_vs_temperature.py`  | `voice_leading_vs_temperature.png` (per-progression VL vs T) |
| `21_chord_melody_fit.py`             | `chord_melody_fit.png` (task-grounded CMF + per-prog VL vs T) |

## How to use

### Stage 1 representation matrix

The next-route Stage 1 controls melody reference frame and chord root frame
independently. Its four cells pair absolute/relative melody with symmetric
192-way compact absolute/relative-root chord codecs, sharing the same 16
quality buckets and vocabulary layout. The historical 1140-way absolute hash
codec remains available only for legacy checkpoint compatibility. No results
have been produced by this scaffold. Generate or inspect the machine-readable
three-seed plan with:

```bash
python -m src.representation_matrix \
    --output /tmp/chord-gpt-stage1-matrix.json --split train
```

The manifest records all four cells, vocabulary layouts, representation
versions, and cache namespaces. Sequence caches written through
`src.representation_matrix` validate this metadata before loading.

Each script is self-contained and produces a JSON or PNG/SVG/MP4 in
`results/`. Every script that needs PyTorch accepts the standard
`--device` flag (CUDA / MPS / CPU); with MPS, all 20 scripts run on a
single Apple-silicon laptop in under 30 minutes total.

```bash
# Re-derive a headline number (example: standard metrics)
uv run --with torch --with musicpy --with mido --with numpy \
    python experiments/scripts/08_standard_metrics.py

# Re-render a paper figure (example: loss curves)
uv run --with matplotlib --with numpy \
    python experiments/figures/10_plot_loss_curves.py
```

After running an experiment, copy its key numbers into
`PAPER_RESULTS.md`. After rendering figures, point the paper
at the corresponding `results/*.png` path.
