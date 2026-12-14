import argparse
import json
from pathlib import Path

from .decode import RHYTHMS
from .midi import arrange


def main():
    p = argparse.ArgumentParser(description="Add an inferred harmony track to a melody MIDI.")
    p.add_argument("midi", type=Path)
    p.add_argument("-o", "--output", type=Path)
    p.add_argument(
        "--track", type=int, help="zero-based melody track, default first non-drum track with notes"
    )
    p.add_argument("--json", type=Path, help="also save chord symbols with start and end ticks")
    p.add_argument(
        "--rhythm",
        choices=RHYTHMS,
        default="free",
        help="free timing (default), compound beats, bar starts, or adaptive grouping of short 6/8 bars",
    )
    args = p.parse_args()
    output = args.output or args.midi.with_name(args.midi.stem + "_arranged.mid")
    if args.json and args.json.resolve() in (output.resolve(), args.midi.resolve()):
        p.error("Choose a separate path for the chord data")
    chords = arrange(args.midi, output, args.track, rhythm=args.rhythm)
    if args.json:
        args.json.write_text(json.dumps(chords, indent=2) + "\n")
    print("  ".join(f"{c['start_tick']}:{c['chord']}" for c in chords))
    print(output)


if __name__ == "__main__":
    main()
