#!/usr/bin/env bash
# Reproduce all bundled example MIDIs from their input melodies.
#
# Run from the project root:
#     bash examples/reproduce.sh
#
# Re-runs the canonical 30-second tour of Chord-GPT for the JOSS paper.

set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

PYTHONPATH=. python examples/reproduce.py --all

echo
echo "=== Inspection of all outputs ==="
PYTHONPATH=. python examples/inspect_midi.py examples/output_harmonized.mid
echo
PYTHONPATH=. python examples/inspect_midi.py examples/second_harmonized.mid