"""Reproduce examples/output_harmonized.mid from examples/input_melody.mid.

Standalone wrapper around scripts.harmonize_midi.main(): loads the
Tonnetz checkpoint and runs the canonical melody→chord inference
pipeline on a user MIDI, writing a 2-track MIDI.

Usage:
    PYTHONPATH=. python examples/reproduce.py \\
        --checkpoint checkpoints/best_unified.pt \\
        --input    examples/input_melody.mid \\
        --output   examples/output_harmonized.mid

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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best_unified.pt")
    p.add_argument("--input", default="examples/input_melody.mid")
    p.add_argument("--output", default="examples/output_harmonized.mid")
    p.add_argument("--time-signature", default="auto",
                   help="Time signature; 'auto' reads from MIDI meta, "
                        "fallback 4/4.")
    p.add_argument("--num-bars", type=int, default=0,
                   help="Number of bars to generate after the seed "
                        "(0 = auto from melody length)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()

    # Delegate to the canonical CLI in scripts.harmonize_midi. This keeps
    # the JOSS demo in lock-step with the project's main user-facing tool.
    from scripts.harmonize_midi import main as hm_main

    # The CLI parses its own args; replicate that behaviour by feeding it
    # a fresh argv.
    backup_argv = sys.argv
    sys.argv = [
        "harmonize_midi.py",
        "--midi", args.input,
        "--out", args.output,
        "--num-bars", str(args.num_bars),
        "--temperature", str(args.temperature),
        "--top-k", str(args.top_k),
        "--device", args.device,
        "--seed", str(args.seed),
        "--checkpoint", args.checkpoint,
    ]
    if args.time_signature and args.time_signature != "auto":
        sys.argv += ["--time-signature", args.time_signature]

    try:
        hm_main()
    finally:
        sys.argv = backup_argv


if __name__ == "__main__":
    main()