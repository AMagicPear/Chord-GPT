# Roadmap

> Current focus: **Tonnetz embedding branch** (`tonnetz-embedding`)

## Status overview

| Phase | Description | Status | Branch |
|:--|:--|:--|:--|
| 0 | Rewrite broken baseline into clean minGPT | Done | `main` |
| 1 | Melody-conditioned chord generation | Done | `main` |
| 2 | Unified model + MIDI loader + multi-metre | Done | `main` |
| 3 | **Tonnetz-relative encoding + key anchoring** | **Active** | `tonnetz-embedding` |
| 4 | Piano-roll web UI (planned) | — | — |
| 5 | Audio input via Spotify Basic Pitch (planned) | — | — |

---

## Phase 3: Tonnetz embedding (current)

**Why we pivoted here**: the Phase 2 unified model works (92.5% ACC on
test set), but two issues became apparent:

1. The chord encoding `token = root_pitch_class * 95 + interval_code`
   spreads 1140 chord tokens across a 12×95 grid where the 12 root
   values are ordered by chromatic pitch, not harmonic function.
2. Inference-time key mismatch: the model's outputs land in the wrong
   key when the user's melody is in a key different from the model's
   "implicit" key.

Phase 3 fixes both with a Tonnetz-based encoding and inference-time
key detection. See [`docs/TONNETZ_DESIGN.md`](docs/TONNETZ_DESIGN.md).

### Done

- [x] `src/tonnetz.py` — (F, C, Q) coordinate math, 1040 chord tokens
- [x] `src/key_detector.py` — Krumhansl-Schmuckler algorithm
- [x] `src/chord_vocab.py` — Tonnetz encode/decode
- [x] `src/melody_parser.py` — relative-pitch parsing
- [x] `src/dataset.py` — tonic extraction from Hooktheory `keys[0]`
- [x] `scripts/harmonize.py` + `scripts/harmonize_midi.py` — key
      detection → relative input → Tonnetz output → absolute MIDI
- [x] 60 unit tests across tonnetz / key_detector / melody_parser / model
- [x] 8K-step training: best val loss **0.2692**
- [x] Test set chord ACC: **92.84%**
- [x] Verified on user's MIDI: detects F major correctly, generates
      F-major-diatonic progression

### Open

- [ ] Compare Tonnetz vs chromatic on identical training data
      (ablation study — to be done after main merge)
- [ ] Decide whether to merge Tonnetz branch into main
- [ ] Quality bucketing: should we expand to 25-30 quality codes?
      Current 15 + "other" covers >95% but loses info on rarer shapes.
- [ ] Add explicit key token at training time (AutoHarmonizer style)
      for stronger key conditioning

---

## Phase 4: Piano-roll web UI (next)

Goal: ship a user-facing web app where musicians can paste a MIDI file,
get a harmonised chord progression back, and tweak parameters live.

Stack candidates:
- Backend: same Python inference, FastAPI wrapper
- Frontend: React + Tone.js for playback, or a simpler Svelte app

### Open questions

- Hosting (HuggingFace Spaces? Vercel + Modal?)
- Whether to expose the model's temperature / top_k to users live
- Whether to show the Tonnetz grid visually so users understand
  what the model is doing

---

## Phase 5: Audio input (planned)

Use Spotify Basic Pitch (or similar) to extract melody from an audio
file, then feed to the same harmonize_midi.py pipeline. The only new
component is audio→MIDI transcription.

---

## Long-term research directions

### Tonnetz-aware loss

Current model uses standard cross-entropy over the chord vocabulary.
An alternative: add a loss term that penalises predicted chord positions
that are "far" in Tonnetz space from the previous chord (encourages
smooth voice leading). This is the most musicologically meaningful
inductive bias but requires custom loss implementation.

### Multi-key training

Mix in some songs with mid-song modulations. The current model assumes
one tonic per song; modulation would require a key-change token (e.g.,
AutoHarmonizer's `<KEY_CHANGE>` marker).

### Continuous Tonnetz

Replace the discrete 13×5×16 token grid with a continuous (F, C, Q)
embedding. The chord token becomes a learned linear projection of these
coordinates. More flexible, but harder to decode back to MIDI.

### Decoder-only → encoder-decoder

Currently a single decoder sees the melody as conditioning. An
encoder-decoder (encoder for melody, decoder for chord progression)
might allow better generalisation across keys.