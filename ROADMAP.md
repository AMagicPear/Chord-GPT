# Chord-GPT Research Roadmap

> **Primary target:** ACM Multimedia 2027.
> **Secondary target:** ISMIR 2027 if the final contribution is primarily
> MIR methodology rather than a multimodal interactive system.

## Research Thesis

Chord-GPT will evolve from a flat-token autoregressive baseline into a
**harmonic-function-aware, transposition-equivariant, full-context melody
harmoniser**.

The central question is:

> Can exact transposition equivariance, structured harmonic relations, and
> full-melody inference improve out-of-key generalisation, harmonic
> coherence, and controllability in melody harmonisation?

Tonnetz remains useful as one source of voice-leading relations, but it is
not treated as a complete theory of harmony. The proposed model separates:

1. **Symmetry:** global pitch transposition (`C12`).
2. **Function:** scale degree, chromatic alteration, quality, and local key.
3. **Relation:** voice leading, common tones, fifth motion, dominant
   resolution, modal mixture, and secondary function.
4. **Structure:** harmonic rhythm, phrase role, cadence, repetition, and
   tension/release.

## Current Baseline

The v1 system is a compact decoder-only Transformer trained on Hooktheory.
After the 2026 protocol audit:

- Teacher-forced root accuracy: `0.9479` relative vs `0.9379` absolute.
- Corrected free-generation root accuracy: `0.3226` relative vs `0.1863`
  absolute (`+13.64 pp`, protocol v2).
- The comparison is pipeline-level: melody normalisation and chord
  vocabulary both change.
- The 1,040-way flat Tonnetz vocabulary does not impose geometric distance
  on `nn.Embedding`; only 174 chord IDs appear in the test split.
- CMF, voice-leading, transition, and temperature results require corrected
  autoregressive regeneration before paper use.

This baseline establishes a promising tonic-relative effect, not yet a
causal Tonnetz result.

## Target Model

Working name: **Harmonic Equivariant Masked Transformer (HEMT)**.

### Inputs

- Complete melody at beat or sixteenth-note resolution.
- Pitch-class activation with octave/range features.
- Meter, bar, beat, phrase, and optional style controls.
- Optional locked chords or cadence constraints.
- Later: hummed/audio melody transcribed with Basic Pitch or an equivalent
  audio-to-note front end.

### Structured Chord Representation

Each chord is represented as a factorised object:

```text
Chord = {
  local_key,
  scale_degree,
  chromatic_alteration,
  quality,
  extension,
  inversion_or_bass
}
```

The initial compact baseline predicts `relative_root x quality`. Later
models use separate conditional heads so rare and unseen combinations can
share statistical strength.

### Harmonic Relation Graph

Nodes are structured chord types. Directed, typed edges include:

- fifth-up / fifth-down;
- Neo-Riemannian `P`, `L`, and `R` where applicable;
- common-tone and parsimonious voice-leading relations;
- predominant -> dominant -> tonic motion;
- secondary dominant and tonicisation;
- modal mixture and borrowed-chord relations;
- bass and inversion movement.

The graph may contribute node embeddings, relation-aware attention biases,
or a target-distance loss. Flat token index distance is never treated as
musical geometry.

### Architecture

```text
complete melody
    -> bidirectional / masked melody encoder
    -> harmonic-rhythm and phrase-anchor heads
    -> masked structured-chord decoder
    -> iterative global refinement
    -> inversion / voicing / audio renderer
```

The preferred generation objective is masked iterative refinement rather
than strictly left-to-right decoding. This lets every chord inspect the
complete melody and supports user-locked harmonic constraints.

## Stage 0: Trustworthy Benchmark

**Goal:** freeze a measurement suite before changing the model.

- [x] Repair shared autoregressive generation and MIDI CLI.
- [x] Correct the absolute-baseline input protocol.
- [x] Re-run the 300-song relative-vs-absolute free-generation comparison.
- [x] Repair token offsets, matched-window voice leading, CMF, MCTD, and
      row-conditional transition bootstrap.
- [ ] Regenerate every withdrawn result from corrected scripts.
- [ ] Add bootstrap confidence intervals and per-song paired tests.
- [ ] Run all central training conditions with at least three seeds.
- [ ] Record dataset hashes, checkpoint hashes, protocol versions, and
      machine-readable experiment manifests.

**Exit gate:** one command reproduces the baseline tables from clean data
and checkpoints without relying on stale caches.

## Stage 1: Representation Controls

**Goal:** determine what caused the v1 improvement.

Train a controlled 2x2 matrix:

| Melody frame | Chord frame |
|:--|:--|
| absolute | absolute root-quality |
| relative | absolute root-quality |
| absolute | relative root-quality |
| relative | relative root-quality |

Then compare these chord representations:

1. Flat absolute root-quality IDs.
2. Compact relative `12 x quality` IDs.
3. Factorised root + quality embeddings and heads.
4. Factorised Tonnetz-coordinate embeddings.
5. Harmonic-relation graph embeddings.

All conditions use matched parameter budgets, data, training tokens,
optimisation steps, seeds, and evaluation protocols.

**Exit gate:** identify whether the gain comes from melody normalisation,
relative chord function, Tonnetz relations, or their interaction.

## Stage 2: C12 Transposition Equivariance

**Goal:** replace key-dependent canonicalisation with a measurable musical
symmetry.

Required property:

```text
f(transpose_k(melody)) = transpose_k(f(melody))
```

Implementation sequence:

1. Add transposition augmentation and an equivariance-consistency loss.
2. Represent pitch classes as circular channels.
3. Implement shared/circular root prediction so root logits rotate exactly
   with the input while quality and function remain invariant.
4. Compare learned approximate equivariance against exact architectural
   equivariance.

Use `C12` as the primary symmetry group. Reflection from `D12` is an
optional ablation because it is not universally style-preserving.

**Key experiments:** held-out keys, imbalanced-key training, all-12-key
consistency, transposed-pair calibration, and oracle-vs-detected-key tests.

## Stage 3: Full-Context Masked Harmonisation

**Goal:** let every chord use the complete melody and both harmonic sides.

- Build separate melody and chord streams.
- Start with all harmony positions masked.
- Predict high-confidence chord-change and cadence anchors first.
- Iteratively unmask or refine remaining structured chord fields.
- Support locked user chords and partial reharmonisation.
- Compare autoregressive encoder-decoder, single-encoder masked modelling,
  and full-to-full masking curricula.

Joint prediction heads:

- harmonic-change boundary;
- scale degree and alteration;
- quality and extension;
- local key / tonicisation;
- cadence type and phrase role.

**Exit gate:** improve melody utilisation, cadence accuracy, and OOD
generalisation without reducing harmonic diversity.

## Stage 4: Directed Harmonic Structure

**Goal:** model functional direction and long-range form beyond Tonnetz.

- Inject the harmonic relation graph through relational attention or a GNN.
- Add a lightweight phrase/cadence planner.
- Predict a tension trajectory rather than hard-coded cadence rewards.
- Support local-key changes and modulation.
- Add theory-aware target distance:

```text
L = L_chord
  + lambda_change * L_harmonic_rhythm
  + lambda_equiv * L_transposition
  + lambda_graph * E[d_graph(prediction, target)]
  + lambda_key * L_local_key
  + lambda_cadence * L_cadence
```

The graph loss measures distance to the target chord. It must not simply
reward small motion between consecutive predictions, which would encourage
static harmony.

## Stage 5: ACM Multimedia System

**Goal:** turn the scientific model into a complete multimodal system.

- Audio/humming input -> melody transcription.
- MIDI and piano-roll editing.
- Symbolic chord output plus rendered audio accompaniment.
- Interactive chord locking, reharmonisation, harmonic density, cadence,
  and style controls.
- Tonnetz/relation-graph path visualisation as an analysis view, not a claim
  that the model literally "thinks" on the grid.
- Export MIDI, chord chart, and rendered audio.
- Measure end-to-end latency and interaction quality.

The ACM MM contribution must include actual cross-modal processing and
user-facing interaction; a web UI alone is not sufficient scientific
multimedia novelty.

## Evaluation

### Core Objective Metrics

- Exact chord, root, quality, and functional accuracy.
- Harmonic-rhythm boundary precision/recall/F1.
- Transposition consistency across all 12 keys.
- Held-out-key and key-imbalance robustness.
- Graph distance to ground truth.
- Melody-chord fit with passing/non-chord tones treated explicitly.
- Voice leading and bass motion.
- Cadence location/type accuracy.
- Chord coverage, entropy, repetition, and collapse rate.
- Constraint-satisfaction rate.

### Generalisation

- Hooktheory in-domain test.
- Wikifonia or a legally distributable lead-sheet corpus.
- Curated jazz standards for out-of-domain evaluation.
- JSB Chorales only as a separate style-transfer stress test; extracted
  pseudo-chords must not be presented as ground-truth lead-sheet harmony.

### Human Evaluation

Run a preregistered, within-subject listening study with:

- the best proposed model;
- the v1 baseline;
- a strong published/reimplemented baseline;
- ground truth;
- a low-quality anchor.

Rate melody fit, harmonic coherence, interestingness, structural closure,
and overall preference separately. Report mixed-effects models or paired
non-parametric tests, confidence intervals, effect sizes, listener musical
experience, and exclusion criteria.

## Ablation Order

| Priority | Comparison | Scientific question |
|:--|:--|:--|
| P0 | 2x2 absolute/relative controls | What caused the v1 gain? |
| P0 | compact vs factorised chord representation | Does decomposition help? |
| P1 | augmentation vs consistency vs exact C12 | Does exact symmetry help? |
| P1 | autoregressive vs masked full-context | Does future melody matter? |
| P1 | no graph vs Tonnetz graph vs full relation graph | Which theory prior helps? |
| P2 | no planner vs cadence/phrase planner | Does explicit structure help? |
| P2 | symbolic input vs audio-transcribed input | How robust is the MM pipeline? |

Preference optimisation such as DPO is deferred until human preferences or
a validated reward model exist. RoPE, SwiGLU, RMSNorm, and Flash Attention
are engineering choices, not headline contributions. Scaling beyond roughly
10-20M parameters is not prioritised until data-scaling evidence supports it.

## Timeline

| Period | Deliverable |
|:--|:--|
| 2026 Q3 | Stage 0 benchmark; Stage 1 compact/factorised controls |
| 2026 Q4 | C12 consistency and exact-equivariant model; held-out-key study |
| 2027 Q1 | Full-context masked model; harmonic graph and cadence planner |
| 2027 Q1-Q2 | Cross-dataset experiments, audio front end, interactive system |
| 2027 Q2 | Human study, paper freeze, supplementary audio/video/demo |
| ACM MM 2027 deadline | Submit the complete scientific and multimedia system |

Conference dates and policies must be rechecked when the official ACM MM
2027 call for papers appears. The same manuscript must not be submitted
simultaneously to overlapping archival venues.

## Paper Narrative

1. Tonic-relative normalisation helps free generation, but flat Tonnetz IDs
   do not establish a geometric prior.
2. Controlled representation experiments identify the actual source of the
   gain.
3. Exact `C12` equivariance improves robustness across keys and reduces data
   fragmentation.
4. Full-context masked harmonisation improves melody use and structural
   closure.
5. A directed harmonic graph adds functional and voice-leading relations
   that Tonnetz alone cannot express.
6. The complete audio-to-harmony interactive system demonstrates practical
   multimedia value and is validated by listeners.

## Immediate Implementation Queue

- [x] Define a versioned `ChordRepresentation` interface.
- [x] Implement matched compact absolute/relative root-quality codecs.
- [x] Build the aligned 2x2 sequence/configuration matrix and isolated cache
      namespaces.
- [ ] Connect the matrix to the shared trainer and run the three-seed sweep.
- [ ] Add seed aggregation and paired confidence intervals.
- [ ] Regenerate corrected baseline metrics.
- [ ] Implement factorised chord heads, then C12 consistency loss.
