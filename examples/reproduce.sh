#!/usr/bin/env bash
# Reproduce examples/output_harmonized.mid from examples/input_melody.mid.
#
# Run from the project root:
#     bash examples/reproduce.sh
#
# Re-runs the canonical 30-second tour of Chord-GPT for the JOSS paper.

set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

PYTHONPATH=. python examples/reproduce.py \
    --checkpoint checkpoints/best_unified.pt \
    --input    examples/input_melody.mid \
    --output   examples/output_harmonized.mid

PYTHONPATH=. python examples/inspect_midi.py examples/output_harmonized.mid