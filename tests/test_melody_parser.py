"""Tests for the melody parser: alignment invariants on real Hooktheory data."""

from __future__ import annotations

import gzip
import json
import unittest

from src.melody_parser import (
    BAR_TOKEN,
    BOS_TOKEN,
    CHORD_TOKEN_OFFSET,
    EOS_TOKEN,
    FRAMES_PER_BAR,
    FRAMES_PER_BEAT,
    MEL_REST,
    MELODY_TOKEN_OFFSET,
    PAD_TOKEN,
    VOCAB_SIZE,
    align_song_to_frames,
    frames_per_bar_for_meter,
    is_chord_token,
    is_melody_token,
    melody_token,
    song_has_required_annotations,
    song_to_unrolled_sequence,
)


HOOKTHEORY_PATH = "data/Hooktheory.json.gz"


def _first_complete_song() -> tuple[str, dict]:
    """Return the first song from Hooktheory that has both melody + harmony."""
    with gzip.open(HOOKTHEORY_PATH, "rt") as fh:
        data = json.load(fh)
    for song_id, payload in data.items():
        annot = payload.get("annotations", {})
        melody = annot.get("melody") or []
        harmony = annot.get("harmony") or []
        if melody and harmony:
            return song_id, payload
    raise RuntimeError("Hooktheory dataset has no usable song")


class TestVocabLayout(unittest.TestCase):

    def test_constants_in_range(self) -> None:
        self.assertEqual(BOS_TOKEN, 0)
        self.assertEqual(EOS_TOKEN, 1)
        self.assertEqual(BAR_TOKEN, 2)
        self.assertEqual(MEL_REST, 3)
        # 60 (oct, pc) combos starting at MELODY_TOKEN_OFFSET(=4)
        self.assertEqual(MELODY_TOKEN_OFFSET + 5 * 12 - 1, MELODY_TOKEN_OFFSET + 59)
        self.assertLess(MELODY_TOKEN_OFFSET + 60, CHORD_TOKEN_OFFSET)
        self.assertEqual(PAD_TOKEN, VOCAB_SIZE - 1)

    def test_melody_token_roundtrip(self) -> None:
        for octave in range(-2, 3):
            for pc in range(12):
                t = melody_token(octave, pc)
                self.assertGreaterEqual(t, MELODY_TOKEN_OFFSET)
                self.assertLess(t, CHORD_TOKEN_OFFSET)
                self.assertTrue(is_melody_token(t))
                self.assertFalse(is_chord_token(t))

    def test_melody_token_out_of_range(self) -> None:
        # octaves outside [-2, 2] and pc outside [0, 11] both -> MEL_REST
        for bad_octave in [-5, 5, 100]:
            self.assertEqual(melody_token(bad_octave, 0), MEL_REST)
        for bad_pc in [-1, 12, 100]:
            self.assertEqual(melody_token(0, bad_pc), MEL_REST)

    def test_chord_token_range(self) -> None:
        self.assertTrue(is_chord_token(CHORD_TOKEN_OFFSET))
        self.assertTrue(is_chord_token(CHORD_TOKEN_OFFSET + 1139))
        self.assertFalse(is_chord_token(CHORD_TOKEN_OFFSET + 1140))
        self.assertFalse(is_melody_token(CHORD_TOKEN_OFFSET))


class TestAlignment(unittest.TestCase):

    def setUp(self) -> None:
        self.song_id, self.payload = _first_complete_song()
        self.annot = self.payload["annotations"]
        self.melody = self.annot["melody"] or []
        self.chords = self.annot["harmony"] or []
        self.total_beats = int(self.annot.get("num_beats") or 0)
        if self.total_beats <= 0:
            # Fall back: take last chord's offset
            self.total_beats = max(int(c["offset"]) for c in self.chords)

    def test_aligned_sequence_covers_expected_length(self) -> None:
        aligned = align_song_to_frames(
            self.melody, self.chords, self.total_beats
        )
        expected_frames = round(self.total_beats * FRAMES_PER_BEAT)
        self.assertEqual(len(aligned), expected_frames)
        # Each entry is (melody, chord); melody in [3, 131), chord in [131, 1271) or None
        for mel, chord in aligned:
            self.assertTrue(is_melody_token(mel))
            if chord is not None:
                self.assertTrue(is_chord_token(chord))

    def test_melody_first_note_is_correctly_placed(self) -> None:
        aligned = align_song_to_frames(
            self.melody, self.chords, self.total_beats
        )
        first_note = self.melody[0]
        expected_frame = round(first_note["onset"] * FRAMES_PER_BEAT)
        expected_token = melody_token(
            first_note["octave"], first_note["pitch_class"]
        )
        self.assertEqual(aligned[expected_frame][0], expected_token)

    def test_unrolled_sequence_has_special_tokens(self) -> None:
        seq = song_to_unrolled_sequence(
            self.melody, self.chords, self.total_beats
        )
        self.assertEqual(seq[0], BOS_TOKEN)
        self.assertEqual(seq[-1], EOS_TOKEN)
        # BAR_TOKEN should appear at least once for songs > 1 bar
        if len(self.chords) > 1:
            self.assertIn(BAR_TOKEN, seq)

    def test_no_chord_fallback_used(self) -> None:
        """The well-formed case should never need the no-chord fallback.

        Hooktheory songs start with a chord at beat 0 and have one
        covering every bar — so aligned chord tokens are never None.
        """
        aligned = align_song_to_frames(
            self.melody, self.chords, self.total_beats
        )
        none_count = sum(1 for _, chord in aligned if chord is None)
        self.assertEqual(none_count, 0)

    def test_has_required_annotations_accepts_good_song(self) -> None:
        self.assertTrue(
            song_has_required_annotations(
                self.melody, self.chords, min_frames=1
            )
        )

    def test_has_required_annotations_rejects_empty(self) -> None:
        self.assertFalse(song_has_required_annotations(None, self.chords))
        self.assertFalse(song_has_required_annotations(self.melody, None))
        self.assertFalse(song_has_required_annotations([], []))
        # Single-note melody (one chord) is too short
        self.assertFalse(
            song_has_required_annotations(
                self.melody[:1], self.chords, min_frames=32
            )
        )


class TestVariableFramesPerBar(unittest.TestCase):
    """Ensure the parser honours arbitrary bar sizes for non-4/4 support."""

    def test_frames_per_bar_for_common_meters(self) -> None:
        # 4/4 -> 16, 3/4 -> 12, 2/4 -> 8, 6/8 -> 12 (six 8ths)
        self.assertEqual(frames_per_bar_for_meter(4, 4), 16)
        self.assertEqual(frames_per_bar_for_meter(3, 4), 12)
        self.assertEqual(frames_per_bar_for_meter(2, 4), 8)
        self.assertEqual(frames_per_bar_for_meter(6, 8), 12)

    def test_three_four_sequence_uses_twelve_frames_per_bar(self) -> None:
        # 3/4 waltz: 3 beats/bar, 6 frames/beat at 16th note -> 18? No,
        # 4 frames/beat at 16th-note grid means 3*4=12 per bar.
        melody = [
            {"onset": float(i), "offset": float(i + 1), "octave": 0,
             "pitch_class": (60 + i) % 12}
            for i in range(6)   # 6 beats = 2 bars of 3/4
        ]
        chords = [{
            "onset": 0, "offset": 6, "root_pitch_class": 0,
            "root_position_intervals": [4, 3], "inversion": 0,
        }]
        seq = song_to_unrolled_sequence(
            melody, chords, total_beats=6, frames_per_bar=12
        )
        # 1 BOS + 12 frames/bar * 2 bars * 2 tokens/frame + 1 BAR + 1 EOS
        expected = 1 + 12 * 2 * 2 + 1 + 1   # 51
        self.assertEqual(len(seq), expected)
        # Verify BAR_TOKEN appears
        self.assertIn(BAR_TOKEN, seq)


if __name__ == "__main__":
    unittest.main()