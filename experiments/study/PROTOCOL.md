# EquiHarm capacity and structured harmonization study

Started 2026-12-14. Training host: `mkt26`; workspace:
`/data/lishen/projects/chord-harmony-study`.

## Capacity experiment

Use the existing EquiHarmMasked implementation, six encoder and six decoder
blocks, 2 local + 2 global time heads and 4 pitch heads. Only fiber width changes:
24, 48, 72, 96, 128, 160. Fix dropout=.15, stride=2, AdamW, batch=32,
learning rate=.0004, weight decay=.05, EMA=.995. Use melody+harmony TRAIN only,
no musical augmentation, no transposition augmentation (the model is exactly
equivariant), max training length=512. Report the actual parameter counts.

Time audit: Hooktheory's timestamps use NOTATED beats (the supplied denominator),
as confirmed by the dataset author's `notebooks/Dataset.ipynb` click-track code:
downbeat = b % beats_per_bar == 0. The legacy EquiHarm encoder incorrectly built
6/8 metric features on a quarter-note clock. Controlled runs rebuild these
features on the dataset's clock (6/8 bar=24 frames, primary beat=12 frames).
MIDI inference explicitly converts quarters to notated beats and predictions
back to original ticks, including meter changes. All study widths use the same
correction. Legacy baselines keep their original inputs. The discarded pilot's
histories are kept only in `experiments/results/capacity-study/timing-audit.json`; its weights are removed.

Stage A screens widths at seed 42, 24 epochs each. Stage B repeats the best
small/medium/large candidates with seeds 17 and 123, using the same schedule.
If the largest model is still improving at the end, extend selected candidates
under an identical schedule before drawing a capacity conclusion. A boundary
optimum requires expanding the range. Do not claim a universal optimal size:
results are conditional on this data, architecture and training budget.

Seed-42 deployment screening placed width 160 at the upper boundary, slightly
ahead of 128. Add width 256 (22,795,623 parameters) as an upper-bound check.
Keep batch 32, optimizer, losses, schedule and data unchanged; activation
checkpointing recomputes encoder/decoder blocks to reduce memory. A behavioral
test checks identical losses, parameter gradients and RNG state with dropout.
This changes compute cost, not the parameterization or effective batch size.
Repeat the expanded candidate if its VALID result changes the recommended range.

Checkpoint selection uses a fixed 384-song VALID subset sampled by song-ID hash,
with the existing free-generation composite score and four unmasking steps.
Evaluate every four epochs, including epoch 1. Full VALID uses twelve steps
after training; tune deployment decoding only on VALID. Also evaluate each run's
screening-best and final-epoch EMA with the shared original deployment decoder
(16 root-probability unmasking steps, two refinement rounds, deglitch enabled,
single masked model, no AR). Select between those two using full VALID and
save `selected.pt`. This checks whether the width ranking depends on the
screening decoder, without opening TEST. Report both shared
screening decoding and deployment decoding if they differ. Record fully masked
EMA loss on the same fixed TRAIN subset and VALID subset to assess overfitting;
training's partially masked loss is not a comparable generalization gap.

VALID audit correction before TEST: the deployment composite uses actual chord
label-change F1 (tolerance 2) for its 10% boundary term, matching structured
calibration; annotated reattacks remain a separate reported metric. The 48-wide
run's final epoch improved root, exact, chroma and actual changes, but was
penalized by reattack timing in the legacy composite. Re-select completed runs
from their saved full-VALID predictions using `capacity_eval --cached`; no
retraining or TEST access is involved. Training screening histories retain the
original onset-based criterion consistently across all seeds. Thus deployment
selection is explicitly restricted to screening-best and final EMA, rather
than claiming the best possible checkpoint over every training epoch.

## New architecture

Preserve EquiHarm's exact pitch equivariance and bidirectional melody context.
Add an explicitly supervised actual-label-change head, separate from same-chord
reattacks; combine frame chord scores, learned change probability and TRAIN-only
transposition-invariant transition priors in a global decoder. Respect native
notated-beat dataset time and MIDI quarter-note time explicitly. Meter preferences are soft and validated,
never fixed changes every N frames. Compare local decoding and global decoding
as an ablation. Match candidate capacity to the scaling result.

Additional VALID-only ablations: re-notate eligible TRAIN 6/4, 9/4, 12/4 clips
as eighth-note compound meters with probability .5, preserving native note/chord
positions and rebuilding accent features (`structured_rhythm`). Report genuine
6/8 separately (only 27 TRAIN / 3 VALID clips), and test notation transfer on
the 96 pure-6/4 VALID clips as a synthetic robustness set. A soft key-conditioned
chord prior is fitted on TRAIN, marginalizing all neural key probabilities;
calibration may leave its weight at zero. Check exhaustive vocabulary decoding
against the pruned candidate decoder for VALID finalists.

Following the batch-one CPU latency audit, add `packed` widths 48 and 96 before
opening TEST. This preserves the same native melody grid and stride-two chord
outputs, but concatenates the four ordered frame embeddings in each notated
beat before six equivariant encoder blocks. Two distinct chord states are
unpacked per beat; the change/key/bass heads, objective and global decoder are
unchanged. There is no masked chord decoder. Width 48 has 433,960 parameters.
This is a separate architecture comparison, never an extra point on the fixed
EquiHarm capacity curve. Partial beats are zero-padded before packing and masked
at the beat level; tests cover padding independence and pitch equivariance.
Use the same 24-epoch schedule and VALID calibration. The small memory footprint
permits shared-GPU runs; training wall times are therefore not comparable.

`packed_pulse` adds a TRAIN-only notation mixture for single-meter 6/4 excerpts:
50% original; 25% same-bar 6/8 transfer; 25% one 6/4 bar rewritten as two 6/8
bars. The last case doubles all notated melody/harmony/key timestamps and the
meter denominator, preserving every event's quarter-note time, and re-encodes
all duration/onset features from original annotations. Other songs are
unchanged. This supplies examples of both one-bar and two-bar compound-meter
harmonic grouping without a hard-coded pulse classifier or forced boundaries.
Add the same two-bar transfer to synthetic VALID stress tests; score these
predictions on the original 6/4 clock so boundary tolerance is physically equal.
Do not describe these synthetic examples as independent genuine-6/8 evidence.

The native-clock variants still degrade when one 6/4 bar is rewritten as two
6/8 bars: identical physical music has twice as many input frames. Add a
`quarter` architecture before TEST, using a uniform eight melody frames per
quarter note and four chord decisions per quarter. Pack eight ordered frames
into one quarter token; retain the same six-layer equivariant encoder, losses,
and calibrated global decoder. Train widths 48 and 96 with 1024-frame crops
aligned to eight frames, preserving the same maximum 128-quarter context as
native-clock 4/4 training. Convert all original event timestamps through the
piecewise meter clock before encoding. Keep exactly the original split IDs.
Project predictions back to the original native annotation grid for selection,
calibration and all reported metrics; tolerances never change with model grid.
This is an additional architecture/time-representation experiment, not a point
on the controlled capacity curve. Synthetic rebar tests must preserve the
encoded melody, chord and key arrays; bar/accent features may differ because
the bar structure itself changes. Report remaining bar-feature sensitivity.
`quarter_pulse` width 48 uses exactly the packed_pulse TRAIN mixture, re-encoded
on this quarter grid, to distinguish clock consistency from missing compound
notation examples. Rebar preserves length, notes, keys and harmonies exactly;
the same-bar tempo-equivalent variant halves physical duration. Keep these
distinct in the interpretation. No augmentation uses VALID/TEST labels.

Before TEST, test a whole-melody soft key mixture on the structured96 and
quarter candidates. Average predicted key probabilities over nonpadding
positions, then marginalize the same TRAIN-fitted chord-given-key prior.
Retain all keys and modes rather than forcing a single tonic. Freeze the base
decoder and compare pooled weights 0, .1, .25, .5, 1 on full VALID, followed by
the same candidate-vocabulary checks. Keep base results as an ablation in a
separate calibration/evaluation directory. The weight may remain zero; choose
the deployed variant by the pre-existing VALID composite. The motivation is
ambiguous melody-only cadences, not a manually specified key for any song.

Once the three structured96 seeds finish, test one equal-weight three-seed
ensemble before TEST. Average normalized chord, action and key probabilities;
average calibrated Bernoulli change probabilities; condition each member's bass
prediction on the common globally chosen chord, then average bass probabilities.
All weights are fixed at one third, with no seed-weight search. Reuse the same
VALID decoder calibration protocol and compare against the best individual.
Count all 9,741,720 parameters and report it separately from single-model
capacity scaling. This is the last planned architecture combination before
freezing the TEST comparison. Include member checkpoint fingerprints and epochs
in the exported bundle; never describe it as a single 3.25M-parameter network.

## Evaluation discipline

Use the supplied Hooktheory TRAIN / VALID / TEST splits. TEST is opened only once
configurations and decoder settings are frozen. This is the same TEST examined
in the earlier Adaptive comparison, not a newly untouched holdout. Include
root/exact/chroma/bass and actual adjacent-label boundary F1 (exact and ±2 native
dataset frames, each one quarter of a notated beat), separately from annotated rearticulation onsets. Report 6/8
and 3/4 subsets and song/artist uncertainty where metadata permits. All models
must receive melody, timing and padding only at generation, never reference
chord/key inputs. Preserve old checkpoints and source data. Store current run
metadata, final weights and compact histories; do not proliferate epoch files.

《珠玉》and other previously heard examples are qualitative development examples,
not independent evidence. Deliver reproducible commands, final metrics,
parameter/performance curves and usable inference for the winning model.
