"""Generate a clean 8-bar MIDI of 'Greensleeves' (16th-c. English folk).

Used as examples/second_melody.mid — a well-known public-domain
melody so the JOSS submission's second example doesn't depend on
user-supplied MIDI of unclear provenance. Replaces the earlier
"Ode to Joy" example, which produced an unhelpfully narrow
chord palette under the Tonnetz model.

Public domain: Greensleeves is an anonymous English traditional
folk song first registered in 1580. The melody is the same as
"What Child is This" (a 19th-c. Christmas carol with original
lyrics by William Chatterton Dix). This script writes the MIDI
from scratch, so no third-party content is included.

Output: examples/second_melody.mid (4/4, 8 bars, A minor, tpb=96,
32 note-ons)
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import mido

    # MIDI pitches (C4 = 60)
    A4, C5, B4, G4, E4, E5, D5 = 69, 72, 71, 67, 64, 76, 74

    q = 96           # quarter note

    # "Alas my love, you do me wrong" / "What child is this..." melody
    # in A minor, 4/4, 8 bars. Classic i-VII-VI-V implied harmony.
    melody_bars = [
        # Bar 1: A A C B  (i chord)
        [(A4, q), (A4, q), (C5, q), (B4, q)],
        # Bar 2: A G E E  (i - VII - VI - V)
        [(A4, q), (G4, q), (E4, q), (E4, q)],
        # Bar 3: A A C B
        [(A4, q), (A4, q), (C5, q), (B4, q)],
        # Bar 4: A G E E
        [(A4, q), (G4, q), (E4, q), (E4, q)],
        # Bar 5: A A E D  (i - V - iv)
        [(A4, q), (A4, q), (E5, q), (D5, q)],
        # Bar 6: C B A A  (VI - V - i)
        [(C5, q), (B4, q), (A4, q), (A4, q)],
        # Bar 7: B C D C  (i - II - III - II)
        [(B4, q), (C5, q), (D5, q), (C5, q)],
        # Bar 8: B A G E  (i - VII - VI - V)
        [(B4, q), (A4, q), (G4, q), (E4, q)],
    ]

    # Sanity-check that every bar sums to 4 beats (= 384 ticks)
    for i, bar in enumerate(melody_bars, 1):
        total = sum(d for _, d in bar)
        assert total == 384, f"bar {i} sums to {total} ticks, expected 384"

    tpb = 96
    mid = mido.MidiFile(type=0, ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    track.append(mido.MetaMessage("time_signature",
                                   numerator=4, denominator=4,
                                   clocks_per_click=24,
                                   notated_32nd_notes_per_beat=8,
                                   time=0))

    for bar in melody_bars:
        for pitch, dur in bar:
            track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=dur))

    track.append(mido.MetaMessage("end_of_track", time=0))

    out_path = ROOT / "examples" / "second_melody.mid"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))

    reloaded = mido.MidiFile(str(out_path))
    n_notes = sum(1 for m in reloaded.tracks[0] if m.type == "note_on" and m.velocity > 0)
    end_tick = sum(m.time for m in reloaded.tracks[0])
    print(f"[greensleeves] wrote {out_path}")
    print(f"[greensleeves] {n_notes} note-on, ends at {end_tick / tpb:.2f} beats "
          f"({end_tick / (tpb * 4):.2f} bars)")


if __name__ == "__main__":
    main()