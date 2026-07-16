"""Tests for the Stage 1 reference-frame and chord-codec matrix."""

from __future__ import annotations

import json

import pytest

from src.chord_representations import (
    AbsolutePitchRepresentation,
    CompactAbsoluteRepresentation,
    CompactRelativeRepresentation,
    LegacyTonnetzRepresentation,
)
from src.chord_vocab import chord_to_quality, encode_chord
from src.representation_matrix import (
    build_four_sequences,
    condition_cache_manifest,
    condition_cache_paths,
    experiment_conditions,
    load_condition_cache,
    matrix_manifest,
    save_condition_cache,
)
from src.sequence_builder import MelodyFrame, SequenceCondition, build_sequence, melody_token
from src.tonnetz import ID_TO_QUALITY_NAME, NUM_QUALITIES


QUALITY_GAPS = {
    "major": [4, 3],
    "minor": [3, 4],
    "dom7": [4, 3, 3],
    "maj7": [4, 3, 4],
    "min7": [3, 4, 3],
    "dim": [3, 3],
    "dim7": [3, 3, 3],
    "aug": [4, 4],
    "sus2": [2, 5],
    "sus4": [5, 2],
    "m7b5": [3, 3, 4],
    "maj9": [4, 3, 4, 3],
    "min9": [3, 4, 3, 4],
    "dom9": [4, 3, 3, 4],
    "add9": [4, 3, 7],
    "other": [],
}


def raw_chord(root: int, quality_id: int, onset: float = 0, offset: float = 1) -> dict:
    return {
        "onset": onset,
        "offset": offset,
        "root_pitch_class": root % 12,
        "root_position_intervals": QUALITY_GAPS[ID_TO_QUALITY_NAME[quality_id]],
        "inversion": 0,
    }


def sample_annotation() -> dict:
    return {
        "melody": [
            {"onset": 0, "offset": 2, "octave": 0, "pitch_class": 2},
            {"onset": 2, "offset": 4, "octave": 0, "pitch_class": 9},
        ],
        "harmony": [
            raw_chord(2, 0, 0, 2),
            raw_chord(9, 1, 2, 4),
        ],
        "num_beats": 4,
        "tonic_pitch_class": 2,
    }


def test_compact_full_192_way_encode_decode_space() -> None:
    representation = CompactRelativeRepresentation()
    seen: set[int] = set()
    tonic = 5
    for relative_root in range(12):
        for quality_id in range(NUM_QUALITIES):
            token = representation.encode_components(relative_root, quality_id)
            decoded = representation.decode(token, tonic)
            encoded_raw = representation.encode(
                raw_chord(tonic + relative_root, quality_id), tonic
            )
            assert encoded_raw == token
            assert decoded.relative_root == relative_root
            assert decoded.absolute_root == (tonic + relative_root) % 12
            assert decoded.quality_id == quality_id
            assert decoded.quality_name == ID_TO_QUALITY_NAME[quality_id]
            seen.add(token)
    assert seen == set(range(192))


def test_compact_functional_mapping_is_identical_across_12_keys() -> None:
    representation = CompactRelativeRepresentation()
    for tonic in range(12):
        token = representation.encode(raw_chord(tonic + 7, 2), tonic)
        assert token == 7 * NUM_QUALITIES + 2


def test_compact_absolute_mapping_is_identical_for_one_raw_chord_across_keys() -> None:
    representation = CompactAbsoluteRepresentation()
    chord = raw_chord(7, 2)
    for tonic in range(12):
        assert representation.encode(chord, tonic) == 7 * NUM_QUALITIES + 2


def test_compact_representations_have_matching_quality_spaces() -> None:
    absolute = CompactAbsoluteRepresentation()
    relative = CompactRelativeRepresentation()
    assert absolute.chord_vocab_size == relative.chord_vocab_size == 12 * NUM_QUALITIES

    for quality_id in range(NUM_QUALITIES):
        absolute_decoded = absolute.decode(
            absolute.encode_components(3, quality_id), tonic_pitch_class=5
        )
        relative_decoded = relative.decode(
            relative.encode_components(3, quality_id), tonic_pitch_class=5
        )
        assert absolute_decoded.quality_id == relative_decoded.quality_id == quality_id
        assert absolute_decoded.quality_name == relative_decoded.quality_name


def test_absolute_and_relative_melody_frames_differ_as_expected() -> None:
    absolute = SequenceCondition(
        "absolute", MelodyFrame.ABSOLUTE, CompactRelativeRepresentation()
    )
    relative = SequenceCondition(
        "relative", MelodyFrame.RELATIVE, CompactRelativeRepresentation()
    )
    annotation = sample_annotation()
    absolute_sequence = build_sequence(
        absolute,
        annotation["melody"],
        annotation["harmony"],
        annotation["num_beats"],
        annotation["tonic_pitch_class"],
    )
    relative_sequence = build_sequence(
        relative,
        annotation["melody"],
        annotation["harmony"],
        annotation["num_beats"],
        annotation["tonic_pitch_class"],
    )
    assert absolute_sequence.tokens[1] == melody_token(0, 2)
    assert relative_sequence.tokens[1] == melody_token(0, 0)
    assert absolute_sequence.tokens[2] == relative_sequence.tokens[2]


def test_all_four_conditions_are_length_and_chord_slot_aligned() -> None:
    sequences = build_four_sequences(sample_annotation())
    values = list(sequences.values())
    assert len(values) == 4
    assert len({len(sequence.tokens) for sequence in values}) == 1
    assert len({sequence.chord_slot_positions for sequence in values}) == 1
    for sequence in values:
        for position in sequence.chord_slot_positions:
            assert sequence.is_chord_slot(position)
            assert sequence.condition.layout.is_chord_token(sequence.tokens[position])


@pytest.mark.parametrize(("beats_per_bar", "beat_unit"), [(3, 4), (6, 8)])
def test_build_four_sequences_uses_annotation_meter(beats_per_bar, beat_unit) -> None:
    annotation = sample_annotation()
    annotation.update({"num_beats": 6, "beats_per_bar": beats_per_bar, "beat_unit": beat_unit})
    sequences = build_four_sequences(annotation)
    for sequence in sequences.values():
        assert sequence.tokens.index(2) == 1 + 12 * 2


def test_explicit_frames_per_bar_overrides_annotation_meter() -> None:
    annotation = sample_annotation()
    annotation.update(
        {"num_beats": 6, "beats_per_bar": 3, "beat_unit": 4, "frames_per_bar": 8}
    )
    for sequence in build_four_sequences(annotation).values():
        assert sequence.tokens.index(2) == 1 + 8 * 2


def test_cache_namespaces_and_manifests_cannot_collide(tmp_path) -> None:
    conditions = experiment_conditions()
    namespaces = {condition.cache_namespace for condition in conditions}
    keys = {condition_cache_manifest(condition, "train")["cache_key"] for condition in conditions}
    assert len(namespaces) == len(conditions)
    assert len(keys) == len(conditions)

    sequences = build_four_sequences(sample_annotation())
    selected = conditions[0]
    save_condition_cache(tmp_path, selected, "train", {"song": sequences[selected.name]})
    assert load_condition_cache(tmp_path, selected, "train")["song"].tokens

    _cache_path, manifest_path = condition_cache_paths(tmp_path, selected, "train")
    manifest = json.loads(manifest_path.read_text())
    manifest["cache_key"] = "wrong-cell"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cache manifest"):
        load_condition_cache(tmp_path, selected, "train")


def test_legacy_wrapper_round_trips_released_token_ids() -> None:
    representation = LegacyTonnetzRepresentation()
    chord = raw_chord(9, 1)
    token = representation.encode(chord, 2)
    assert token == encode_chord(chord, 2)
    features = representation.extract_features(chord, 2)
    decoded = representation.decode(token, 2)
    assert decoded.relative_root == features.relative_root
    assert decoded.absolute_root == features.absolute_root
    assert decoded.quality_id == features.quality_id


def test_absolute_codec_matches_historical_baseline_algorithm() -> None:
    representation = AbsolutePitchRepresentation()
    chord = raw_chord(7, 2)
    # This is the documented root * 95 + historical interval hash layout.
    assert representation.encode(chord, 0) == 7 * 95 + 34
    decoded = representation.decode(representation.encode(chord, 0), 2)
    assert decoded.absolute_root == 7
    assert decoded.relative_root == 5
    assert decoded.quality_id is None


@pytest.mark.parametrize("invalid", [-1, 192, "1"])
def test_invalid_compact_ids_are_rejected(invalid) -> None:
    with pytest.raises(ValueError):
        CompactRelativeRepresentation().decode(invalid, 0)


def test_invalid_quality_and_legacy_ids_are_rejected() -> None:
    compact = CompactRelativeRepresentation()
    with pytest.raises(ValueError, match="quality_id"):
        compact.encode_components(0, NUM_QUALITIES)
    with pytest.raises(ValueError):
        LegacyTonnetzRepresentation().decode(-1, 0)
    with pytest.raises(ValueError):
        AbsolutePitchRepresentation().decode(1140, 0)


def test_matrix_manifest_is_explicit_about_planned_not_completed_runs() -> None:
    manifest = matrix_manifest("validation")
    assert manifest["results_status"] == "not_run"
    assert manifest["seeds"] == [1729, 2718, 3141]
    assert {entry["melody_frame"] for entry in manifest["conditions"]} == {
        "absolute",
        "relative",
    }
    assert {
        entry["chord_representation"]["name"] for entry in manifest["conditions"]
    } == {"compact_absolute", "compact_relative"}
