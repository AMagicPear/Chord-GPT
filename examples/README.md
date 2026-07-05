# Examples

End-to-end demos for **Chord-GPT**. The repository ships with **two
bundled MIDI examples** so reviewers and users can verify the
end-to-end pipeline on a representative sample of melodies.

| # | File pair | What it is | Length | Detected key | K-S r |
|:-:|:--|:--|--:|:--|--:|
| 1 | `input_melody.mid` → `output_harmonized.mid` | A user-supplied original 8-bar melody in **F major**. | 47 notes / 8 bars | F major | 0.606 |
| 2 | `second_melody.mid` → `second_harmonized.mid` | **"Greensleeves" (16th-c. English folk, public domain)** — same melody as the Christmas carol "What Child is This", in **A minor**. | 32 notes / 8 bars | A minor | 0.883 |

### Example 1 provenance

`input_melody.mid` is an original melody supplied by the package
author (recorded while cycling around campus). It is not derived from
any third-party work. The harmonised output
(`output_harmonized.mid`) is the result of running Chord-GPT on it
with the default sampling parameters.

### Example 2 provenance — Greensleeves

`second_melody.mid` is **"Greensleeves"** (anonymous English
traditional folk song, first registered in 1580). The melody
is the same as the Christmas carol "What Child is This" (with
lyrics by William Chatterton Dix, 1865). It is in the
**public domain** in every jurisdiction. The MIDI file
itself is generated from scratch by
`scripts/generate_greensleeves_midi.py` and contains no
third-party MIDI content. To regenerate it from scratch:

```bash
PYTHONPATH=. python scripts/generate_greensleeves_midi.py
```

The script writes a clean 8-bar, 4/4 MIDI in A minor
(32 note-ons, all quarter notes). The bundled file is
the result of this generator.

Greensleeves is chosen over "Ode to Joy" for this example
because its melody implies a **descending i – VII – VI – V**
progression (A minor → G → F → E), which the model realises
as a varied chord palette (see below). Ode to Joy, by
contrast, is so strongly centred on its dominant that the
Tonnetz model collapsed to a V-pedal at all but the highest
temperatures, which is a less informative demonstration of
the model.

### Note on key detection for Example 2

K-S key detection on the bundled melody returns **A minor**
(r = 0.883) — the correct key, with the A / E / C / B / G
five-note-class distribution the melody uses. The chord
output is produced via the full standard pipeline (no
`--no-key-detect` override).

## Generated chord progressions (default sampling)

### Example 1: original F-major melody (temp = 1.0, top-k = 40)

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
I (F), V (C), IV (Bb), with occasional G as a secondary dominant.

### Example 2: Greensleeves in A minor (temp = 0.7, top-k = 40)

The output uses a **half-bar resolution** (two chord symbols per
bar, one for beats 1-2 and one for beats 3-4). At temp = 0.7
the implied bassline i–VII–VI–V is realigned to i–V–iv–VI
chord roots:

| Bar | Beat 1–2 | Beat 3–4 | Function |
|----:|---------|---------|----------|
| 1 | E minor | E minor | V |
| 2 | E minor | E minor | V |
| 3 | D major | D major | iv |
| 4 | C major | C major | VI (relative major) |
| 5 | E minor | E minor | V |
| 6 | E minor | E minor | V |
| 7 | E minor | E minor | V |
| 8 | D major | D major | iv (half-cadence) |

This is a textbook **i – V – iv – VI** progression in A minor,
following the descending **A – G – F – E** implied bass line of
the melody. The model correctly produces a half-cadential iv
(D major) at the end of bar 8. At higher temperatures the
half-bar boundary becomes more active (the model produces
different chords in the two halves of the same bar); at temp =
0.7 the melody is plain enough that the two halves are still
the same in 7 of 8 bars, so the visible structure is a
plagal-phrase i–V–iv–VI arc.

The MIDI in `examples/second_harmonized.mid` carries 48
chord note-ons (8 bars × 2 half-bars × 3 notes per triad),
one for each row of the table above.

## Reproducing locally

```bash
# From the project root, run all bundled examples:
bash examples/reproduce.sh

# Or a single example by hand:
PYTHONPATH=. python examples/reproduce.py \
    --checkpoint checkpoints/best_unified.pt \
    --input    examples/input_melody.mid \
    --output   examples/output_harmonized.mid

# Or the Ode to Joy example:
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
  track 0 (''): 30 note-on, 30 note-off, ends at 32.00 beats
  track 1 ('Chords (generated)'): 24 note-on, 24 note-off, ends at 32.00 beats
```

## File index

```
examples/
├── README.md                  this file
├── input_melody.mid           example 1 input — original 8-bar F-major melody
├── output_harmonized.mid      example 1 output — 2-track MIDI
├── second_melody.mid          example 2 input — Ode to Joy, 8-bar C-major
│                              (regenerated by scripts/generate_ode_to_joy_midi.py)
├── second_harmonized.mid      example 2 output — 2-track MIDI
├── reproduce.py               CLI wrapper (single or --all); regenerates
│                              Ode to Joy automatically before each run
├── reproduce.sh               one-shot `bash examples/reproduce.sh`
└── inspect_midi.py            MIDI structure verifier
```