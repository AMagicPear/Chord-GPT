"""Manifest and cache infrastructure for the Stage 1 2x2 study.

Run ``python -m src.representation_matrix --output /tmp/matrix.json`` to
inspect the planned cells. This module creates no training result claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

from .chord_representations import (
    CompactAbsoluteRepresentation,
    CompactRelativeRepresentation,
)
from .melody_parser import frames_per_bar_for_meter
from .sequence_builder import (
    BuiltSequence,
    MelodyFrame,
    SequenceCondition,
    build_sequence,
)


MATRIX_VERSION = "stage1-v2"
EXPERIMENT_SEEDS = (1729, 2718, 3141)


def experiment_conditions() -> tuple[SequenceCondition, ...]:
    """Return the four fixed cells, each with an independent codec object."""
    return (
        SequenceCondition(
            "absolute_melody__compact_absolute_chord",
            MelodyFrame.ABSOLUTE,
            CompactAbsoluteRepresentation(),
        ),
        SequenceCondition(
            "relative_melody__compact_absolute_chord",
            MelodyFrame.RELATIVE,
            CompactAbsoluteRepresentation(),
        ),
        SequenceCondition(
            "absolute_melody__compact_relative_chord",
            MelodyFrame.ABSOLUTE,
            CompactRelativeRepresentation(),
        ),
        SequenceCondition(
            "relative_melody__compact_relative_chord",
            MelodyFrame.RELATIVE,
            CompactRelativeRepresentation(),
        ),
    )


def _cache_key(condition: SequenceCondition, split: str) -> str:
    identity = {
        "matrix_version": MATRIX_VERSION,
        "split": split,
        "melody_frame": condition.melody_frame.value,
        "chord_representation": condition.chord_representation.metadata(),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def condition_cache_paths(
    cache_dir: Path | str, condition: SequenceCondition, split: str
) -> tuple[Path, Path]:
    """Return sequence and manifest paths isolated by both matrix axes."""
    root = Path(cache_dir) / condition.cache_namespace
    return root / f"{split}.pkl", root / f"{split}.manifest.json"


def condition_cache_manifest(condition: SequenceCondition, split: str) -> dict[str, Any]:
    """Build a validation manifest stored beside each condition's cache."""
    return {
        "matrix_version": MATRIX_VERSION,
        "split": split,
        "condition": condition.metadata(),
        "cache_key": _cache_key(condition, split),
        "status": "prepared",
    }


def save_condition_cache(
    cache_dir: Path | str,
    condition: SequenceCondition,
    split: str,
    sequences: dict[str, BuiltSequence],
) -> Path:
    """Persist sequences with a manifest that rejects cross-condition reuse."""
    cache_path, manifest_path = condition_cache_paths(cache_dir, condition, split)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(sequences, handle)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(condition_cache_manifest(condition, split), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return cache_path


def load_condition_cache(
    cache_dir: Path | str, condition: SequenceCondition, split: str
) -> dict[str, BuiltSequence]:
    """Load only a cache whose on-disk manifest exactly matches its cell."""
    cache_path, manifest_path = condition_cache_paths(cache_dir, condition, split)
    with manifest_path.open(encoding="utf-8") as handle:
        actual = json.load(handle)
    expected = condition_cache_manifest(condition, split)
    if actual != expected:
        raise ValueError(
            "cache manifest does not match the requested melody frame and chord representation"
        )
    with cache_path.open("rb") as handle:
        return pickle.load(handle)


def build_four_sequences(annotation: dict[str, Any]) -> dict[str, BuiltSequence]:
    """Construct all aligned matrix sequences from one Hooktheory annotation.

    ``annotation`` is the shape returned by ``dataset.load_full_annotations``.
    The explicit alignment check turns an accidental layout change into an
    immediate error instead of a silently confounded experiment.
    """
    required = ("melody", "harmony", "num_beats", "tonic_pitch_class")
    missing = [key for key in required if key not in annotation]
    if missing:
        raise ValueError(f"annotation missing required fields: {', '.join(missing)}")
    if "frames_per_bar" in annotation:
        frames_per_bar = int(annotation["frames_per_bar"])
    else:
        frames_per_bar = frames_per_bar_for_meter(
            int(annotation.get("beats_per_bar", 4)),
            int(annotation.get("beat_unit", 4)),
        )
    built = {
        condition.name: build_sequence(
            condition,
            annotation["melody"],
            annotation["harmony"],
            int(annotation["num_beats"]),
            int(annotation["tonic_pitch_class"]),
            frames_per_bar=frames_per_bar,
        )
        for condition in experiment_conditions()
    }
    sequences = list(built.values())
    expected_length = len(sequences[0].tokens)
    expected_slots = sequences[0].chord_slot_positions
    if any(
        len(sequence.tokens) != expected_length
        or sequence.chord_slot_positions != expected_slots
        for sequence in sequences[1:]
    ):
        raise AssertionError("matrix conditions must have aligned sequence layouts")
    return built


def matrix_manifest(split: str = "train") -> dict[str, Any]:
    """Return the machine-readable plan; it intentionally contains no metrics."""
    return {
        "matrix_version": MATRIX_VERSION,
        "purpose": "separate melody reference frame from chord representation",
        "split": split,
        "seeds": list(EXPERIMENT_SEEDS),
        "results_status": "not_run",
        "conditions": [
            {
                **condition.metadata(),
                "cache_key": _cache_key(condition, split),
            }
            for condition in experiment_conditions()
        ],
    }


def write_matrix_manifest(path: Path | str, split: str = "train") -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(matrix_manifest(split), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the Chord-GPT Stage 1 matrix manifest.")
    parser.add_argument("--output", type=Path, help="JSON manifest output path")
    parser.add_argument("--split", default="train", help="dataset split named in cache keys")
    args = parser.parse_args()
    manifest = matrix_manifest(args.split)
    if args.output:
        write_matrix_manifest(args.output, args.split)
        print(args.output)
    else:
        print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
