# Examples

End-to-end demos for **Chord-GPT**.

| File | What it is | How to reproduce |
|------|------------|------------------|
| `input_melody.mid` | A user-supplied 8-bar melody in **F major** (47 note-ons, ends at 31.75 beats ≈ 7.94 bars). Detected key: **F major**, K-S correlation r = 0.606. Melody pitch classes: {C, Eb, F, G, Bb} — entirely diatonic to F major. | Originally a hand-played MIDI imported from the user's session. |
| `output_harmonized.mid` | The Tonnetz model conditioned on the input melody (default sampling, temp=1.0, top-k=40). 2 tracks: original melody + generated chord progression (24 note-ons, ends at 32.00 beats = 8 bars). | `bash reproduce.sh` below. |
| `reproduce.py` | A self-contained Python script that loads `checkpoints/best_unified.pt`, runs `scripts/harmonize_midi` logic on `input_melody.mid`, and writes `output_harmonized.mid`. | See below. |
| `reproduce.sh` | One-shot shell wrapper. Runs `reproduce.py` and reports track lengths. | `bash reproduce.sh` |

## Generated chord progression (default sampling)

| Bar | Chord root | Quality |
|----:|-----------|---------|
| 1 | C | major |
| 2 | Bb | major |
| 3 | Bb | major |
| 4 | Bb | major |
| 5 | Bb | maj7 |
| 6 | Bb | major |
| 7 | Bb | major |
| 8 | Bb | major |

In F major this is **V → IV → IV → IV → IVmaj7 → IV → IV → IV** — i.e. a
plausible but somewhat modal colouring (the heavy IV-bias is an artefact
of the small test melody). Lower temperatures yield a more typical
I–V–I cadence (see the temperature-sweep MIDIs in `data/`).

## Reproducing locally

```bash
# From the project root
bash examples/reproduce.sh

# Or by hand:
PYTHONPATH=. python examples/reproduce.py \
    --checkpoint checkpoints/best_unified.pt \
    --input   examples/input_melody.mid \
    --output  examples/output_harmonized.mid

# Sanity-check the output
PYTHONPATH=. python examples/inspect_midi.py examples/output_harmonized.mid
```

Expected output (from `inspect_midi.py`):

```
=== examples/output_harmonized.mid ===
tracks: 2  type: 1  ticks_per_beat: 96
  track 0 (''): 47 note-on, 47 note-off, ends at 31.75 beats
  track 1 ('Chords (generated)'): 24 note-on, 24 note-off, ends at 32.00 beats
```