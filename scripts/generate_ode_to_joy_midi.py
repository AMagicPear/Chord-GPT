"""Generate a clean 8-bar MIDI of "Ode to Joy" (Beethoven's 9th, 1824).

Used as examples/second_melody.mid — a well-known public-domain melody
so the JOSS submission's second example doesn't depend on
user-supplied MIDI of unclear provenance.

Public domain: Beethoven died in 1827; the melody was composed in 1824.
This particular MIDI transcription is generated from scratch by this
script and is therefore also public domain (no third-party MIDI was
copied).

Output: examples/second_melody.mid  (4/4, 8 bars, C major, tpb=96)
"""

from __future__ import annotations

from pathlib import Path
import sys

# Make src/ importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import mido

    # Pitch numbers (C4 = 60, MIDI standard)
    E4, F4, G4, A4 = 64, 65, 67, 69
    C4, D4 = 60, 62

    # (midi_pitch, duration_in_ticks_at_tpb_96)
    # ticks-per-quarter = 96
    q = 96           # quarter note
    eighth = 48      # eighth note
    dh = 96 * 3      # dotted half = 3 quarters

    # 8 bars of the first phrase of Ode to Joy, in C major, 4/4.
    # Bar 4 and bar 8 use dotted-half + two eighths (3 + 0.5 + 0.5 = 4 beats).
    melody_bars = [
        # Bar 1: E E F G
        [(E4, q), (E4, q), (F4, q), (G4, q)],
        # Bar 2: G F E D
        [(G4, q), (F4, q), (E4, q), (D4, q)],
        # Bar 3: C C D E
        [(C4, q), (C4, q), (D4, q), (E4, q)],
        # Bar 4: E. D D
        [(E4, dh), (D4, eighth), (D4, eighth)],
        # Bar 5: E E F G
        [(E4, q), (E4, q), (F4, q), (G4, q)],
        # Bar 6: G F E D
        [(G4, q), (F4, q), (E4, q), (D4, q)],
        # Bar 7: C C D E
        [(C4, q), (C4, q), (D4, q), (E4, q)],
        # Bar 8: E. D C
        [(E4, dh), (D4, eighth), (C4, eighth)],
    ]

    # Sanity-check that every bar sums to 4 beats (= 384 ticks)
    for i, bar in enumerate(melody_bars, 1):
        total = sum(d for _, d in bar)
        assert total == 384, f"bar {i} sums to {total} ticks, expected 384"

    # Write MIDI
    tpb = 96
    mid = mido.MidiFile(type=0, ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    # Add a tempo meta (120 BPM = 500000 µs/beat) and 4/4 time signature
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    track.append(mido.MetaMessage("time_signature",
                                   numerator=4, denominator=4,
                                   clocks_per_click=24,
                                   notated_32nd_notes_per_beat=8,
                                   time=0))

    # Emit notes (melody-only, single track)
    for bar in melody_bars:
        for pitch, dur in bar:
            track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=dur))

    # End-of-track
    track.append(mido.MetaMessage("end_of_track", time=0))

    out_path = ROOT / "examples" / "second_melody.mid"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))

    # Sanity-check the saved file
    reloaded = mido.MidiFile(str(out_path))
    n_notes = sum(1 for m in reloaded.tracks[0] if m.type == "note_on" and m.velocity > 0)
    end_tick = sum(m.time for m in reloaded.tracks[0])
    print(f"[ode-to-joy] wrote {out_path}")
    print(f"[ode-to-joy] {n_notes} note-on, ends at {end_tick / tpb:.2f} beats "
          f"({end_tick / (tpb * 4):.2f} bars)")


if __name__ == "__main__":
    main()