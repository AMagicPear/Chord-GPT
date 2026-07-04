# ChordGPT Roadmap

> From a chord-progression generator to a user-friendly tool that turns a
> user's melody into a chord chart.

---

## 1. The end vision

A web app where a musician (or casual user) feeds in a melody — by tapping
notes on a piano roll, by humming into the microphone, or by playing a MIDI
keyboard — and gets back a coherent, harmonically interesting chord
progression. The output is editable, renderable as a chord chart / score,
and exportable to MIDI for use in their DAW.

The neural model is the engine, not the product. The UX is the product.

## 2. Why melody-conditioned generation is the core

This is the single feature that defines the tool. Without it, the model is
just a random chord-progression generator — fun to demo but useless in any
real creative flow. With it, the model becomes a co-writer that fills in
the part of the music most users can't write themselves.

Doing this well requires three sub-capabilities, all missing today:
1. Reading user melody as input (symbolic or audio)
2. Generating chords **conditioned on** that melody
3. Returning the result in a usable form (chord chart, MIDI, audio)

Phase 1 of this roadmap delivers #2 in isolation (CLI + Gradio). Phases
2–3 wrap a UX around it.

## 3. Where we are vs where we're going

| layer                          | today                                  | target                          |
|--------------------------------|----------------------------------------|---------------------------------|
| **Model**                      | chord-progression completion only      | melody → chord generation        |
| **Data**                       | Hooktheory chord dicts (only)           | melody + chords via miditok      |
| **Vocab**                      | 1140 chord classes                      | 1140 chords + ~128 pitches + ~10 special |
| **Architecture**               | decoder-only GPT                       | keep decoder-only, single seq    |
| **Sampling**                   | unconditional autoregressive            | melody-conditioned chord only     |
| **Input UX**                   | none                                   | piano roll → audio              |
| **Output UX**                  | terminal text                          | chord chart + MIDI + audio       |
| **Evaluation**                 | test perplexity                        | 6 standard MIR metrics          |

What works already is enough to support Phase 1. What doesn't gets built
in Phase 1 (model) or Phase 2+ (UX).

## 4. Roadmap, three phases

### Phase 1 — melody → chord model (this phase)

Deliverable: a Python script that takes a melody (as MIDI notes or a Python
list of pitches with timing) and returns a chord progression. Trains on
Hooktheory's existing JSON, evaluates against standard MIR metrics,
ships as a Gradio demo for fast user testing.

Effort: ~3-4 weeks of focused work for one person.

### Phase 2 — piano roll web app

Deliverable: a Next.js (or Streamlit) web app where users click notes on a
piano roll, hit "generate", and see chords appear in real time below the
input. Output is exportable as MIDI. Looks like a small DAW plugin.

Effort: ~3-4 weeks.

### Phase 3 — audio input + production polish

Deliverable: same UI, plus a "record yourself humming" button using
Spotify Basic Pitch for audio → MIDI transcription, with an editable
intermediate piano roll so the user can fix transcription errors before
chord generation. Deploy publicly.

Effort: ~6-8 weeks.

Phases are sequential because Phase 2+3 need a stable Phase 1 model.

---

## 5. Phase 1 — implementation

This section is dense on purpose. By the end of reading it you should be
able to implement Phase 1 in 3-4 weeks without further design questions.

### 5.1 Goals

- **Primary**: model takes a melody and outputs chord-aligned chord tokens
- **Stretch**: same model can be called *unconditionally* (today's behavior)
  and used as the Phase 0 baseline for ablation
- **Non-goal**: this phase does NOT produce a UI, a real-MIDI loader, or
  audio input. Those are Phases 2 and 3.

### 5.2 Key decisions

#### Decision 1 — representation: unified single-sequence vocab

Hooktheory gives us chord timing at the **bar** level, and melody notes
with individual **onset** in beats within the bar. We need a joint
representation for these in one model.

**Choice**: a single token sequence where every beat-level position emits
a (melody-or-rest, active-chord-or-unchanged) pair. Quantize to 8th notes
(small enough to capture rhythmic content, coarse enough to keep sequences
tractable).

Concrete format, per beat:
```
[BOS]
[BAR_0_START]
  beat 1:  <melody_pitch_or_REST>   <chord_or_SAME>
  beat 2:  <melody_pitch_or_REST>   <chord_or_SAME>
  ...
[BAR_1_START]
  ...
[EOS]
```

Why not separate encoder-decoder? **Because our existing
`src/model.py` (decoder-only Transformer) needs zero architectural
changes.** Adding an encoder would double the code surface and require a
training-loop rewrite. The unified-vocab approach reuses every line of
model.py, dataset.py, train.py and is straightforward to extend later if
encoder-decoder becomes necessary.

Why not REMI/CPWord style with miditok-managed event vocab? **Premature
for Phase 1.** miditok shines when you need MIDI round-trip; Phase 1
operates entirely in token space. The migration path to miditok is open
(see §5.6) but doesn't block Phase 1.

#### Decision 2 — chord vocabulary keeps the current 1140 classes

**The current `src/chord_vocab.py` is already correct for Phase 1.**

- It encodes root_pitch_class + interval shape → 95 × 12 = 1140 ids
- It round-trips to musicpy for decoding
- It's stable, tested, and already used by the deployed baseline

We just give it new neighbour tokens (melody pitches, special tokens)
and expand the embedding matrix. The 1140-class chord vocabulary is NOT
replaced.

Why not switch to chord *symbols* (`Cmaj7`, `Am`, …) for compactness?
The 1140-class form is more granular than typical "lead sheet" chord
notation and has been validated end-to-end. Keeping it preserves the
ability to regress to a charset of standard chord names later if desired;
the reverse migration is harder.

#### Decision 3 — training-time alignment = beat grid

Hooktheory's `annotations.melody` is a list of `{onset, pitch}` dicts
(semitones-from-tonic inside a bar) and `annotations.harmony` is a list of
`{onset, offset, root_pitch_class, root_position_intervals, inversion}`
chord dicts at the bar level.

The alignment step:

1. Convert `onset` (beats) to 8th-note grid → indices in [0, 8)
2. For each 8th-note position, find the active chord (by `bar` and
   `offset` from the harmony list)
3. Build the per-beat sequence

Edge cases to handle:

- A melody note that spans multiple 8th notes (duration > 1 beat) →
  emit the same pitch at each covered position, OR emit only at onset
  and let `<SUSTAIN>` fill the rest. **For V1 we emit at every 8th.**
- A new chord that starts in the middle of a bar (chord_onset ≠ 0) →
  emit `<CHORD>` once at the change point, then `<CHORD_SAME>` for
  subsequent 8th notes that bar
- A bar where no melody note plays in 8 N → emit `<REST>` for those 8ths
- A song with no melody annotation → drop the song (rare in Hooktheory
  but possible)

#### Decision 4 — inference: melody-conditioned chord completion

The Phase 1 model is trained autoregressively on the unified sequence.
At inference:

- The user gives a melody (list of pitches per 8th-note beat)
- We build the sequence **up to and including** each beat's `<chord_or_SAME>`
  position, but the `<melody_or_rest>` positions always get the **ground
  truth melody** token (we don't sample there)
- At each `<chord_or_SAME>` position we sample from the model's softmax
  constrained to the chord vocabulary only (mask out melody/special tokens)

Implementation:

- Modify `model.generate()` to take a `(seed_indices, condition_indices)`
  pair — `seed_indices` is the part of the sequence used to prime
  context, `condition_indices` is the part that's forced at inference
- This is a small addition (~30 lines)

Stretch: for unconditional sampling, just call the old `generate()`.

### 5.3 Vocab details

Total vocabulary = 1271 tokens.

| family         | range          | count | source |
|----------------|----------------|-------|--------|
| `BOS`, `EOS`   | 0, 1           | 2     | new    |
| `BAR`          | 2              | 1     | new    |
| melody pitch   | 3 … 130        | 128   | new    |
| `REST`         | 131            | 1     | new    |
| chord tokens   | 132 … 1271     | 1140  | existing `src/chord_vocab.py` |

Note: PAD is reserved as 1272. Existing `chord vocab` mapping
(root_pitch × 95 + interval_code) shifts up by 131 in the new vocab. **Reuse
the same int math by adding an offset** — don't change
`encode_chord`/`decode_chord`'s internal representation.

### 5.4 Data path

**New file**: `src/melody_parser.py`

```
Hooktheory JSON
  ├── existing `load_harmonies(split)` returns chords
  └── new `load_melodies(split)` returns melody notes (same dict shape)
  └── new `align_to_grid(chords, melodies, grid='eighth')` returns list of
        (melody_token_or_REST, chord_token_or_SAME) per 8th-note beat
```

**Updated**: `src/dataset.py`
- `ChordDataset` becomes a `TokenDataset` that takes the aligned pairs
- `get_batch` keeps working; vocab_size parameter changes to 1272

**Eval cache**: pickled aligned sequences for fast warm load (same trick
as the chord-only cache).

### 5.5 Training config

Reuse `src/train.py` as-is. New config:

| param        | value                           | rationale |
|--------------|---------------------------------|-----------|
| `vocab_size` | 1272                            | new vocab  |
| `block_size` | 64 (was 16)                     | each block covers ~8 bars now |
| `n_layer`    | 4                               | unchanged |
| `n_embd`     | 192                             | bump slightly: vocab grew 12% |
| `--steps`    | 8000                            | similar to chord-only baseline |
| `--patience` | 6                               | unchanged |

Training data yields ~340K aligned chord tokens → ~1.36M joint tokens. The
existing 4-layer / 192-embd model has ~600K params, comfortably
underparameterised for this size — no overfit risk, no dropout changes
needed.

Loss: same `F.cross_entropy(ignore_index=-1)` over the joint vocab. **Mask
out melody positions in the loss** so the model is only graded on chord
predictions. (Melody is fully observed during training, so predicting it
is trivial and uninformative.)

### 5.6 Migration path to miditok (Phase 3 prep)

Don't migrate now. When Phase 3 needs real MIDI I/O:

1. Train a miditok `REMI` tokenizer on the Hooktheory MIDI tarball
   (which lives at `/Volumes/PerryDisk/MIDI数据集/HookTheory_Test_MIDI.tar.gz`
   and the train/valid equivalents)
2. Replace `melody_parser.py` with miditok-tokenized sequences
3. Chord tokens already encoded; embed them as `use_chords=True` events
4. Generate → miditok decode → multi-track MIDI back

This migration is mechanical because the unified-vocab design in §5.2
already segregates families (melody / chord / special).

### 5.7 Evaluation

Don't add new metrics yet. Start with:

- **val loss** under the same regime as Phase 0 (should drop ~0.4-0.6 nats)
- **ACC** — frame-level accuracy of predicted chord at each beat vs ground
  truth. Report on val and test splits.
- **Qualitative**: dump 10 conditioned samples from each of 20 random
  melodies, save JSON + ChordGPT-readable prose

Once the model is working, add these as stretch in the same PR:

- **CTnCTR** (chord-tone to non-chord-tone ratio): measure how often each
  emitted chord contains at least one of the concurrent melody pitches
- **CC** (chord coverage): distinct chords used / total emitted

Skip the rest until Phase 2; they need the UX to matter.

### 5.8 Files to add or change

```
src/
  chord_vocab.py      MODIFIED  (add 131 token offset on top of existing 1140)
  melody_parser.py    NEW       (chords + melodies -> aligned (m, c) pairs)
  dataset.py          MODIFIED  (TokenDataset supersedes ChordDataset;
                                vocab_size parametrised)
  model.py            MODIFIED  (generate() takes (seed, condition);
                                class renamed ChordMelodyGPT but keeps GPTConfig)
  train.py            MODIFIED  (mask melody positions in loss; new defaults)
scripts/
  harmonize.py        NEW       (melody-or-MIDI in, chord progression out)
  prepare_dataset.py  UNCHANGED (still downloads Hooktheory; melody parser
                                reads the same JSON)
tests/
  test_melody_parser.py NEW     (alignment invariants)
  test_chord_vocab.py   UNCHANGED (the 1140 chord mapping is stable)
  test_model.py         MODIFIED (test conditioned generate)
```

Three new scripts deserve attention:

- `scripts/harmonize.py` — entry point. Loads model, accepts a melody
  (either a Python list `[60, None, 62, 64, …]` or a MIDI file via
  music21), returns chord progression as both a list of symbols and a
  .mid file via `musicpy.write()`.
- `scripts/evaluate.py` — already exists; add `--cond-melody` flag.

### 5.9 Done criteria for Phase 1

All of the following must hold:

- [ ] `python -m unittest discover tests` passes (now with
      test_melody_parser)
- [ ] `python scripts/harmonize.py --melody "[60, None, 62, 64, 65]"`
      prints a chord progression in under 5 seconds on CPU
- [ ] val loss at `--steps 8000` is below 1.5 nats (chord-only baseline
      landed at 2.60 — conditioning usually helps)
- [ ] `python scripts/evaluate.py --split test` reports ACC ≥ 0.35
      (AutoHarmonizer reports ~0.40 on Wikifonia; we expect ≥0.45 on
      Hooktheory's 5×-larger, modern-pop-only dataset)
- [ ] A new `best.pt` is committed via the existing LFS pipeline, README
      is updated to mention melody-conditioning

When all five pass: **Phase 1 done, ship a Gradio demo in a day and
move to Phase 2.**

---

## 6. Tools and library decisions

| need                  | choice                  | rationale                                                     |
|-----------------------|-------------------------|---------------------------------------------------------------|
| MIDI I/O (Phase 1: read user melodies) | `music21` (already familar via musicpy) | avoids miditok dependency until Phase 3 |
| audio → MIDI (Phase 3) | Spotify Basic Pitch    | free, OSS Python lib, ships ONNX runtime, best quality       |
| MIDI round-trip (Phase 3) | miditok REMI         | standard, HF integration, multi-tokenizer support              |
| data viz (Phase 2)    | VexFlow                 | mature, MIT, renders to SVG / canvas                          |
| audio synth (Phase 2) | Tone.js                | WebAudio wrapper, plays MIDI in browser, MIT                  |
| web UI (Phase 2)      | Next.js                 | SSR for SEO-able demo pages, fast HMR; or Streamlit if fast to ship is paramount |
| deployment (Phase 3)  | Modal / Hugging Face Spaces | cheap, model + UI in one hosted env                       |

## 7. Risks and mitigations

| risk                                              | likelihood | impact | mitigation |
|---------------------------------------------------|------------|--------|-----------|
| Hooktheory melody annotations are sparse / noisy   | medium     | medium | fall back to chord-only model; report stats |
| Joint-sequence model overfits on melody-positions | low        | low    | mask melody in loss, ignore_index=-1 |
| Generated chords sound "right but boring"         | high       | medium | sampling temperature > 1.0, top-k small; later add key conditioning |
| Audio transcription (Phase 3) is too lossy        | high       | high   | piano-roll edit step in UI; never feed raw audio straight to harmonizer |
| User's melody is in unsupported time signature    | medium     | low    | quantise to 4/4; document the limitation |

## 8. Decision log (so future you remembers why)

- **Unified single-sequence vocab, not encoder-decoder.** Reuses
  `src/model.py` unchanged. Encoder-decoder is easy to add later if joint
  modelling plateaus.
- **Keep 1140-class chord vocab, don't switch to symbols.** It's working,
  granular, and migrating later is strictly easier than migrating now.
- **Mask melody positions in training loss.** Predicting the next observed
  pitch is trivial when the user's melody is fully observed; grading on it
  teaches nothing and biases the loss.
- **Beat grid = 8th notes, not 16ths.** Halves sequence length, covers
  all melody note onsets in Hooktheory (smallest `onset` increment is 0.5
  beat), keeps training tractable.
- **Skip miditok in Phase 1.** Defer until Phase 3 needs real MIDI output;
  the unified-sequence design composes with it cleanly when needed.

---

## 9. What this looks like when done

A musician opens `harmonize.chordgpt.app`. They hum for 12 seconds. A
piano roll appears; they correct two wrong notes. They click **Generate
Chords**, and in under a second:

- A chord chart appears below the roll (Cmaj · Dm7 · G7 · Cmaj …)
- A playback button auditions both melody and chords
- A "Download MIDI" button exports a 2-track MIDI file ready to drag
  into Logic / Ableton / FL Studio

They didn't have to think about voice leading, secondary dominants, or
borrowed chords. They hummed; the model harmonised.

That's Phase 3. Phase 1 gets us partway there. Phase 2 makes it usable.
Phase 3 makes it lovable.

---

*Last updated: 2026-07-04. Owner: AMagicPear. Phase 1 owner-actionable
from this commit forward.*