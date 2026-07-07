"""Inspect a MIDI file and print track / note summary.

Used to verify that the harmonised MIDI is well-formed (two tracks,
matching bar lengths, no orphan note-on/off pairs).

Usage:
    PYTHONPATH=. python examples/inspect_midi.py path/to/file.mid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    args = p.parse_args()

    import mido
    mid = mido.MidiFile(args.path)
    print(f"\n=== {args.path} ===")
    print(f"tracks: {len(mid.tracks)}  type: {mid.type}  "
          f"ticks_per_beat: {mid.ticks_per_beat}")
    for i, track in enumerate(mid.tracks):
        n_on = sum(1 for m in track if m.type == "note_on" and m.velocity > 0)
        n_off = sum(1 for m in track if m.type == "note_off")
        end_tick = sum(m.time for m in track)
        beats = end_tick / mid.ticks_per_beat
        print(f"  track {i} ({track.name!r}): "
              f"{n_on} note-on, {n_off} note-off, ends at {beats:.2f} beats")


if __name__ == "__main__":
    main()