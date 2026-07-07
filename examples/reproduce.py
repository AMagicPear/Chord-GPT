"""Reproduce the bundled example MIDIs.

This is a thin wrapper around scripts.harmonize_midi.main(). It can
either process a single (input, output) pair, or run all bundled
examples in sequence.

Usage:
    # Single MIDI (defaults match examples/input_melody.mid)
    PYTHONPATH=. python examples/reproduce.py

    # Different MIDI
    PYTHONPATH=. python examples/reproduce.py \\
        --input  examples/second_melody.mid \\
        --output examples/second_harmonized.mid

    # All bundled examples
    PYTHONPATH=. python examples/reproduce.py --all

This script is the canonical 30-second tour of Chord-GPT for the
JOSS submission. It depends on mido (for MIDI I/O) and the package's
own src/ and scripts/ modules.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the package importable when run from anywhere
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# All bundled (input, output) MIDI pairs in examples/. The harmoniser
# is invoked once per pair.
#
# Each entry is (input_path, output_path, kwargs_for_harmonize_midi).
# Example 2 (Greensleeves) is run at temperature 0.7 so the
# progression shows the i-VII-VI implied harmony rather than a
# collapsed V-pedal.
BUNDLED_EXAMPLES: list[tuple[str, str, dict]] = [
    ("examples/input_melody.mid",   "examples/output_harmonized.mid",
     {"temperature": 1.0}),
    ("examples/second_melody.mid",  "examples/second_harmonized.mid",
     {"temperature": 0.7}),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--input", default=BUNDLED_EXAMPLES[0][0])
    p.add_argument("--output", default=BUNDLED_EXAMPLES[0][1])
    p.add_argument("--all", action="store_true",
                   help="Run every bundled example in sequence.")
    p.add_argument("--time-signature", default="auto",
                   help="Time signature; 'auto' reads from MIDI meta, "
                        "fallback 4/4.")
    p.add_argument("--num-bars", type=int, default=0,
                   help="Number of bars to generate after the seed "
                        "(0 = auto from melody length)")
    p.add_argument("--temperature", type=float, default=None,
                   help="Override temperature for all examples "
                        "(default: 1.0 for example 1, 0.7 for example 2)")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def run_one(checkpoint, input_path, output_path, *,
            time_signature, num_bars, temperature, top_k, device, seed,
            key=None, mod="major"):
    """Invoke scripts.harmonize_midi.main() on one (input, output) pair."""
    from scripts.harmonize_midi import main as hm_main

    backup_argv = sys.argv
    sys.argv = [
        "harmonize_midi.py",
        "--midi", input_path,
        "--out", output_path,
        "--num-bars", str(num_bars),
        "--temperature", str(temperature),
        "--top-k", str(top_k),
        "--device", device,
        "--seed", str(seed),
        "--checkpoint", checkpoint,
    ]
    if time_signature and time_signature != "auto":
        sys.argv += ["--time-signature", time_signature]
    if key is not None:
        sys.argv += ["--key", key, "--mod", mod]

    try:
        hm_main()
    finally:
        sys.argv = backup_argv


def main():
    args = parse_args()
    if args.all:
        for inp, outp, kw in BUNDLED_EXAMPLES:
            print(f"\n{'=' * 60}\n[reproduce] {inp} -> {outp}\n{'=' * 60}")
            # Use per-example temperature unless user overrode
            temp = args.temperature if args.temperature is not None else kw["temperature"]
            run_one(args.checkpoint, inp, outp,
                    time_signature=args.time_signature,
                    num_bars=args.num_bars,
                    temperature=temp,
                    top_k=args.top_k,
                    device=args.device,
                    seed=args.seed,
                    key=kw.get("key"),
                    mod=kw.get("mod", "major"))
    else:
        # Single mode: use example 1's defaults unless user overrode
        temp = args.temperature if args.temperature is not None else 1.0
        run_one(args.checkpoint, args.input, args.output,
                time_signature=args.time_signature,
                num_bars=args.num_bars,
                temperature=temp,
                top_k=args.top_k,
                device=args.device,
                seed=args.seed)


if __name__ == "__main__":
    main()