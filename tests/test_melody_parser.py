"""Tests for the relative-pitch melody parser (Tonnetz version).

Run: python tests/test_melody_parser.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.melody_parser import (
    BAR_TOKEN,
    BOS_TOKEN,
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    CHORD_VOCAB_SIZE,
    EOS_TOKEN,
    FRAMES_PER_BAR,
    FRAMES_PER_BEAT,
    MEL_REST,
    MELODY_OCTAVE_MAX,
    MELODY_OCTAVE_MIN,
    MELODY_TOKEN_OFFSET,
    MELODY_VOCAB_END,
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


# ---------------------------------------------------------------------------
# Vocab layout
# ---------------------------------------------------------------------------
def test_special_tokens():
    assert BOS_TOKEN == 0
    assert EOS_TOKEN == 1
    assert BAR_TOKEN == 2
    assert MEL_REST == 3


def test_melody_vocab_layout():
    assert MELODY_TOKEN_OFFSET == 4
    # Melody tokens: 5 octaves × 12 pitch classes = 60
    assert MELODY_VOCAB_END == MELODY_TOKEN_OFFSET + 60


def test_chord_vocab_layout():
    assert CHORD_TOKEN_OFFSET == MELODY_VOCAB_END
    assert CHORD_VOCAB_SIZE == 1040  # 13 * 5 * 16
    assert CHORD_VOCAB_END == CHORD_TOKEN_OFFSET + CHORD_VOCAB_SIZE


def test_pad_token_after_chord_vocab():
    assert PAD_TOKEN == CHORD_VOCAB_END


# ---------------------------------------------------------------------------
# Melody token encoding
# ---------------------------------------------------------------------------
def test_melody_token_basic():
    # C4 (octave 0, pitch class 0) → 4 + 2*12 + 0 = 28
    assert melody_token(0, 0) == 28
    # G5 (octave 1, pitch class 7) → 4 + 3*12 + 7 = 47
    assert melody_token(1, 7) == 47


def test_melody_token_octave_bounds():
    # Octave at the lower bound (-2) gives token 4 (lowest melody token)
    assert melody_token(-2, 0) == MELODY_TOKEN_OFFSET
    # Octave at the upper bound (+2) gives token 4 + 4*12 + 11 = 63
    assert melody_token(2, 11) == MELODY_TOKEN_OFFSET + 4 * 12 + 11


def test_melody_token_out_of_range_collapses_to_rest():
    assert melody_token(-3, 0) == MEL_REST
    assert melody_token(3, 0) == MEL_REST
    assert melody_token(0, 12) == MEL_REST
    assert melody_token(0, -1) == MEL_REST


def test_is_melody_token():
    assert is_melody_token(MEL_REST)
    assert is_melody_token(28)
    assert is_melody_token(MELODY_VOCAB_END - 1)
    assert not is_melody_token(MELODY_VOCAB_END)
    assert not is_melody_token(CHORD_TOKEN_OFFSET)
    assert not is_melody_token(PAD_TOKEN)


def test_is_chord_token():
    assert is_chord_token(CHORD_TOKEN_OFFSET)
    assert is_chord_token(CHORD_TOKEN_OFFSET + 500)
    assert is_chord_token(CHORD_VOCAB_END - 1)
    assert not is_chord_token(CHORD_VOCAB_END)
    assert not is_chord_token(BOS_TOKEN)
    assert not is_chord_token(PAD_TOKEN)


# ---------------------------------------------------------------------------
# Meter helpers
# ---------------------------------------------------------------------------
def test_frames_per_bar_4_4():
    assert frames_per_bar_for_meter(4, 4) == 16


def test_frames_per_bar_3_4():
    assert frames_per_bar_for_meter(3, 4) == 12


def test_frames_per_bar_6_8():
    assert frames_per_bar_for_meter(6, 8) == 12


def test_frames_per_bar_unsupported():
    try:
        frames_per_bar_for_meter(4, 16)
        assert False, "should have raised"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# align_song_to_frames — RELATIVE pitch
# ---------------------------------------------------------------------------
def _make_note(onset, offset, octave, pitch_class):
    return {
        "onset": onset,
        "offset": offset,
        "octave": octave,
        "pitch_class": pitch_class,
    }


def test_align_melody_relative_to_tonic():
    """A melody in D major (tonic=2) should have its notes converted to relative."""
    # In D major, scale tones are: D(2), E(4), F#(6), G(7), A(9), B(11), C#(1)
    # Their relative pitches (offset from D): 0, 2, 4, 5, 7, 9, 11
    # But Hooktheory stores them as ABSOLUTE pitch classes. So a melody
    # note at D4 (absolute pitch_class=2) with tonic=2 becomes relative 0.
    melody = [_make_note(0, 1, 0, 2)]   # D4
    chords = []
    aligned = align_song_to_frames(melody, chords, total_beats=1, tonic_pitch_class=2)
    # The frame should have melody_token(octave=0, relative_pc=0)
    assert aligned[0][0] == melody_token(0, 0)


def test_align_melody_absolute_becomes_relative():
    """Verify absolute → relative conversion."""
    # D major song (tonic=2). Absolute G4 (pitch_class=7) becomes relative 5
    melody = [_make_note(0, 1, 0, 7)]   # G4 absolute
    chords = []
    aligned = align_song_to_frames(melody, chords, total_beats=1, tonic_pitch_class=2)
    assert aligned[0][0] == melody_token(0, 5)


def test_align_chord_relative_to_tonic():
    """Chord with absolute root in D major should encode relative."""
    # D major (tonic=2). V chord = A major (root_pitch_class=9 absolute).
    # Relative root = (9 - 2) % 12 = 7 (V in relative space).
    # Hooktheory uses gap notation: [4, 3] for major triad (root+0, root+4, root+7).
    chords = [{
        "onset": 0,
        "offset": 4,
        "root_pitch_class": 9,
        "root_position_intervals": [4, 3],     # major triad (gaps: M3, m3)
        "inversion": 0,
    }]
    aligned = align_song_to_frames([], chords, total_beats=4, tonic_pitch_class=2)
    # align_song_to_frames stores the raw Tonnetz token (CHORD_TOKEN_OFFSET
    # is added later in song_to_unrolled_sequence).
    from src.tonnetz import (
        relative_to_tonnetz, tonnetz_token, QUALITY_NAME_TO_ID,
    )
    F, C, Q = relative_to_tonnetz(7, QUALITY_NAME_TO_ID["major"])
    expected_chord_token = tonnetz_token(F, C, Q)
    for frame_idx in range(16):  # 4 beats × 4 frames/beat = 16 frames
        assert aligned[frame_idx][1] == expected_chord_token


def test_align_handles_rest():
    """Frames with no melody note should have MEL_REST."""
    melody = [_make_note(0, 1, 0, 2)]   # only beat 0-1 has a note
    chords = []
    aligned = align_song_to_frames(melody, chords, total_beats=2, tonic_pitch_class=0)
    # Frame 0-3 are within the note (onset=0, offset=1 → frames 0,1,2,3)
    # Frame 4-7 should be MEL_REST
    assert aligned[0][0] == melody_token(0, 2)
    assert aligned[3][0] == melody_token(0, 2)
    assert aligned[4][0] == MEL_REST


def test_align_zero_duration_safe():
    """A note with onset == offset should still occupy at least one frame."""
    melody = [_make_note(0, 0, 0, 2)]
    chords = []
    aligned = align_song_to_frames(melody, chords, total_beats=1, tonic_pitch_class=0)
    assert aligned[0][0] == melody_token(0, 2)


# ---------------------------------------------------------------------------
# song_to_unrolled_sequence
# ---------------------------------------------------------------------------
def test_sequence_structure():
    """Sequence should start with BOS and end with EOS, with bars in between."""
    melody = [_make_note(0, 4, 0, 0)]   # C4 over 1 bar
    chords = [{
        "onset": 0,
        "offset": 4,
        "root_pitch_class": 0,             # C
        "root_position_intervals": [4, 3], # C major (gap notation)
        "inversion": 0,
    }]
    seq = song_to_unrolled_sequence(melody, chords, total_beats=4, tonic_pitch_class=0)
    assert seq[0] == BOS_TOKEN
    assert seq[-1] == EOS_TOKEN
    # No BAR tokens for single-bar song
    assert BAR_TOKEN not in seq[1:-1]


def test_sequence_multiple_bars():
    """Multi-bar song should have BAR_TOKEN between bars."""
    melody = [
        _make_note(0, 4, 0, 0),
        _make_note(4, 8, 0, 2),
    ]
    chords = [
        {"onset": 0, "offset": 4, "root_pitch_class": 0,
         "root_position_intervals": [4, 3], "inversion": 0},
        {"onset": 4, "offset": 8, "root_pitch_class": 2,
         "root_position_intervals": [4, 3], "inversion": 0},
    ]
    seq = song_to_unrolled_sequence(melody, chords, total_beats=8, tonic_pitch_class=0)
    # BOS + bar0_frames + BAR + bar1_frames + EOS
    assert seq.count(BAR_TOKEN) == 1
    assert seq[0] == BOS_TOKEN
    assert seq[-1] == EOS_TOKEN


def test_sequence_frame_pairs_mel_then_chord():
    """Within a bar, frames should alternate: melody, chord, melody, chord."""
    melody = [_make_note(0, 4, 0, 0)]
    chords = [{
        "onset": 0, "offset": 4, "root_pitch_class": 0,
        "root_position_intervals": [4, 3], "inversion": 0,
    }]
    seq = song_to_unrolled_sequence(melody, chords, total_beats=4, tonic_pitch_class=0)
    # After BOS: 16 frames * 2 tokens = 32 tokens, then EOS
    body = seq[1:-1]
    assert len(body) == 32
    # Even positions are melody, odd are chord
    for i in range(16):
        mel_pos = 2 * i
        chord_pos = 2 * i + 1
        assert is_melody_token(body[mel_pos]), f"frame {i}: pos {mel_pos} not melody"
        assert is_chord_token(body[chord_pos]), f"frame {i}: pos {chord_pos} not chord"


# ---------------------------------------------------------------------------
# song_has_required_annotations
# ---------------------------------------------------------------------------
def test_song_has_required_annotations_basic():
    song = {
        "annotations": {
            "melody": [_make_note(0, 4, 0, 0)],
            "harmony": [{
                "onset": 0, "offset": 4, "root_pitch_class": 0,
                "root_position_intervals": [4, 7], "inversion": 0,
            }],
        }
    }
    # 4 beats * 4 frames = 16 frames of melody; min_frames=10 should pass
    assert song_has_required_annotations(song, min_frames=10)


def test_song_has_required_annotations_short_melody():
    song = {
        "annotations": {
            "melody": [_make_note(0, 0.5, 0, 0)],     # 0.5 beats = 2 frames
            "harmony": [{
                "onset": 0, "offset": 4, "root_pitch_class": 0,
                "root_position_intervals": [4, 7], "inversion": 0,
            }],
        }
    }
    assert not song_has_required_annotations(song, min_frames=10)


def test_song_has_required_annotations_no_melody():
    song = {"annotations": {"melody": [], "harmony": []}}
    assert not song_has_required_annotations(song, min_frames=10)


# ---------------------------------------------------------------------------
# Run as script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import traceback
    fns = [
        test_special_tokens,
        test_melody_vocab_layout,
        test_chord_vocab_layout,
        test_pad_token_after_chord_vocab,
        test_melody_token_basic,
        test_melody_token_octave_bounds,
        test_melody_token_out_of_range_collapses_to_rest,
        test_is_melody_token,
        test_is_chord_token,
        test_frames_per_bar_4_4,
        test_frames_per_bar_3_4,
        test_frames_per_bar_6_8,
        test_frames_per_bar_unsupported,
        test_align_melody_relative_to_tonic,
        test_align_melody_absolute_becomes_relative,
        test_align_chord_relative_to_tonic,
        test_align_handles_rest,
        test_align_zero_duration_safe,
        test_sequence_structure,
        test_sequence_multiple_bars,
        test_sequence_frame_pairs_mel_then_chord,
        test_song_has_required_annotations_basic,
        test_song_has_required_annotations_short_melody,
        test_song_has_required_annotations_no_melody,
    ]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  ok  {fn.__name__}")
        except AssertionError:
            failed += 1
            print(f"  FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)