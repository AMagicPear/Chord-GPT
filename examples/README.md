# Examples

End-to-end demos for **Chord-GPT**. The repository ships with **two
bundled MIDI examples** so reviewers and users can verify the
end-to-end pipeline on a representative sample of melodies.

| # | File pair | What it is | Length | Detected key | K-S r |
|:-:|:--|:--|--:|:--|--:|
| 1 | `input_melody.mid` → `output_harmonized.mid` | An 8-bar melody in **F major** with characteristic pop-melodic motion. Diatonic to F major. | 47 notes / 8 bars | F major | 0.606 |
| 2 | `second_melody.mid` → `second_harmonized.mid` | An 8-bar melody in **C major** with a clearer key signature (all diatonic tones + one passing D). | 45 notes / 8 bars | C major | 0.890 |

Both input files were imported from the user's session.

## Generated chord progressions (default sampling, temp=1.0, top-k=40)

### Example 1: F-major melody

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
melody.

### Example 2: C-major melody

| Bar | Chord roots present | Most common |
|----:|--------------------|------------|
| 1 | G major, G sus4 | G major (V) |
| 2 | G major, G sus4 | G major |
| 3 | G sus4 | G sus4 |
| 4 | G major, G sus4 | G major |
| 5 | G major, G sus4 | G major |
| 6 | G major, G sus4 | G major |
| 7 | G major, G sus4 | G major |
| 8 | G major, G sus4 | G major |

For this clearer C-major melody the model collapses to a V-pedal (G
major / G sus4) under default temperature — i.e. it leans on the
dominant for sustained tension. Lowering the temperature or
restricting top-k will produce a more typical I–V–I–IV cadence.
See the temperature-sweep MIDIs in `data/` for examples of how the
sampling parameters affect output style.

## Reproducing locally

```bash
# From the project root, run all bundled examples:
bash examples/reproduce.sh

# Or a single example by hand:
PYTHONPATH=. python examples/reproduce.py \
    --checkpoint checkpoints/best_unified.pt \
    --input    examples/input_melody.mid \
    --output   examples/output_harmonized.mid

PYTHONPATH=. python examples/reproduce.py \
    --checkpoint checkpoints/best_unified.pt \
    --input    examples/second_melody.mid \
    --output   examples/second_harmonized.mid

# Sanity-check both outputs
PYTHONPATH=. python examples/inspect_midi.py examples/output_harmonized.mid
PYTHONPATH=. python examples/inspect_midi.py examples/second_harmonized.mid
```

Expected output (from `inspect_midi.py`):

```
=== examples/output_harmonized.mid ===
tracks: 2  type: 1  ticks_per_beat: 96
  track 0 (''): 47 note-on, 47 note-off, ends at 31.75 beats
  track 1 ('Chords (generated)'): 24 note-on, 24 note-off, ends at 32.00 beats

=== examples/second_harmonized.mid ===
tracks: 2  type: 1  ticks_per_beat: 96
  track 0 (''): 45 note-on, 45 note-off, ends at 31.00 beats
  track 1 ('Chords (generated)'): 24 note-on, 24 note-off, ends at 32.00 beats
```

## File index

```
examples/
├── README.md                  this file
├── input_melody.mid           example 1 input — 8-bar F-major melody
├── output_harmonized.mid      example 1 output — 2-track MIDI
├── second_melody.mid          example 2 input — 8-bar C-major melody
├── second_harmonized.mid      example 2 output — 2-track MIDI
├── reproduce.py               CLI wrapper (single or --all)
├── reproduce.sh               one-shot `bash examples/reproduce.sh`
└── inspect_midi.py            MIDI structure verifier
```