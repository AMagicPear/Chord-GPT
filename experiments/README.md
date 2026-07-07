# Experiments for Paper

This directory contains all the experiments and analysis scripts needed
for the paper on Tonnetz-relative chord encoding.

## Layout

```
experiments/
  README.md                          this file
  PLAN.md                            detailed experiment plan with timings
  results/                           output JSON / plots for each experiment
    full_test_eval.json
    ablation_tonnetz_vs_absolute.json
    voice_leading.json
    diversity.json
    key_detection.json
    oracle_key_ablation.json
  scripts/                           analysis scripts (one per experiment)
    01_full_test_eval.py
    02_train_absolute_baseline.py
    03_ablation_eval.py
    04_voice_leading.py
    05_diversity.py
    06_key_detection.py
    07_oracle_key_ablation.py
  PAPER_RESULTS.md                    running results document (filled in as we go)
```

## Phase 1 — must-have for paper (~6-8 h)
1. **Full test set evaluation** — accurate ACC on all 2723 test songs
2. **Tonnetz vs absolute ablation** — retrain absolute-pitch baseline, compare
3. **Voice leading metric** — mean Tonnetz distance, parallel-motion counts
4. **Diversity metrics** — distinct-n, self-BLEU across samples

## Phase 2 — strongly recommended (~4 h)
5. **K-S accuracy vs ground-truth tonic** — confusion matrix
6. **Oracle key ablation** — model with ground-truth key vs detected key

## Phase 3 — optional (~8-15 h)
7. **Error analysis** — manual bucketing of worst outputs
8. **AutoHarmonizer comparison** — separate paper's reported numbers

## How to use this directory

Each script is self-contained and produces a JSON in `results/`. After
running an experiment, copy its key numbers into `PAPER_RESULTS.md`.