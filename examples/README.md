# Examples

End-to-end demos for **Chord-GPT**.

| File | What it is | How to reproduce |
|------|------------|------------------|
| `input_melody.mid` | A user-supplied 8-bar melody in **F major** (47 note-ons, ends at 31.75 beats ≈ 7.94 bars). Detected key: **F major**, K-S correlation r = 0.606. Melody pitch classes: {C, Eb, F, G, Bb} — entirely diatonic to F major. | Originally a hand-played MIDI imported from the user's session. |
| `output_harmonized.mid` | The Tonnetz model conditioned on the input melody (default sampling, temp=1.0, top-k=40). 2 tracks: original melody + generated chord progression (24 note-ons, ends at 32.00 beats = 8 bars). | `bash reproduce.sh` below. |
| `reproduce.py` | A self-contained Python script that loads `checkpoints/best_unified.pt`, runs `scripts/harmonize_midi` logic on `input_melody.mid`, and writes `output_harmonized.mid`. | See below. |
| `reproduce.sh` | One-shot shell wrapper. Runs `reproduce.py` and reports track lengths. | `bash reproduce.sh` |

## Generated chord progression (default sampling, temp=1.0, top-k=40)

For each bar, the most common chord token is reported. The full
per-frame output is in the MIDI file.

| Bar | Chord roots present | Most common |
|----:|--------------------|------------|
| 1 | C major, F major | F major (V ↔ I) |
| 2 | C major, F major | F major |
| 3 | Bb major, F major | F major |
| 4 | C major, F major, G major | F major |
| 5 | C major, F major | F major |
| 6 | Bb major, C major, F major | F major |
| 7 | Bb major, C major | C major |
| 8 | C major, F major, G major | F major |

The progression stays entirely inside the F-major diatonic palette:
I (F), V (C), IV (Bb), with occasional G as a secondary dominant. This
is consistent with typical pop-music harmonisation of an F-major
melody. Lower temperatures yield a more typical I–V–I cadence (see the
temperature-sweep MIDIs in `data/`).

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