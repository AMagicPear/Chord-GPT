"""Regression tests for the shared melody-conditioned generation path."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import mido

from experiments._absolute_vocab import (
    CHORD_TOKEN_OFFSET as ABS_CHORD_OFFSET,
    CHORD_VOCAB_END as ABS_CHORD_END,
    VOCAB_SIZE as ABS_VOCAB_SIZE,
    song_to_unrolled_sequence_absolute,
)
from scripts.harmonize import (
    build_input_sequence,
    generate_melody_conditioned,
    load_melody_mido,
    quarter_beats_per_bar,
)
from src.melody_parser import (
    BAR_TOKEN,
    BOS_TOKEN,
    CHORD_TOKEN_OFFSET,
    CHORD_VOCAB_END,
    EOS_TOKEN,
    is_chord_token,
    melody_token,
)


class FixedLogitModel:
    def __init__(self, vocab_size: int, preferred_token: int):
        self.config = SimpleNamespace(vocab_size=vocab_size, block_size=64)
        self.preferred_token = preferred_token

    def __call__(self, idx: torch.Tensor):
        logits = torch.full(
            (idx.size(0), idx.size(1), self.config.vocab_size),
            -100.0,
            device=idx.device,
        )
        logits[:, :, self.preferred_token] = 100.0
        return logits, None


def test_generation_replaces_only_tonnetz_chord_slots():
    preferred = CHORD_TOKEN_OFFSET + 7
    model = FixedLogitModel(CHORD_VOCAB_END + 1, preferred)
    sequence = [
        BOS_TOKEN,
        melody_token(0, 0),
        CHORD_TOKEN_OFFSET,
        BAR_TOKEN,
        melody_token(0, 7),
        CHORD_TOKEN_OFFSET + 1,
        EOS_TOKEN,
    ]

    generated = generate_melody_conditioned(
        model,
        sequence,
        device=torch.device("cpu"),
        temperature=1e-5,
        top_k=None,
    )

    assert generated == [
        BOS_TOKEN,
        melody_token(0, 0),
        preferred,
        BAR_TOKEN,
        melody_token(0, 7),
        preferred,
        EOS_TOKEN,
    ]


def test_generation_honours_absolute_vocab_slice():
    preferred = ABS_CHORD_OFFSET + 500
    model = FixedLogitModel(ABS_VOCAB_SIZE, preferred)
    melody = [{"onset": 0, "offset": 1, "octave": 0, "pitch_class": 9}]
    placeholder = [{
        "onset": 0,
        "offset": 1,
        "root_pitch_class": 9,
        "root_position_intervals": [4, 3],
    }]
    sequence = song_to_unrolled_sequence_absolute(melody, placeholder, 1)

    generated = generate_melody_conditioned(
        model,
        sequence,
        device=torch.device("cpu"),
        temperature=1e-5,
        top_k=None,
        chord_token_offset=ABS_CHORD_OFFSET,
        chord_vocab_end=ABS_CHORD_END,
    )

    chord_positions = [
        i for i, token in enumerate(sequence)
        if ABS_CHORD_OFFSET <= token < ABS_CHORD_END
    ]
    assert chord_positions
    assert all(generated[i] == preferred for i in chord_positions)
    assert all(
        generated[i] == token
        for i, token in enumerate(sequence)
        if i not in chord_positions
    )


def test_midi_length_uses_note_end_time(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("note_on", note=60, velocity=64, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=960))
    path = tmp_path / "two_beats.mid"
    midi.save(path)

    _, total_beats, _, _, _ = load_melody_mido(path, track_index=0)

    assert total_beats == 2


def test_six_eight_bar_uses_three_quarter_beats_and_twelve_frames():
    assert quarter_beats_per_bar(6, 8) == 3
    sequence = build_input_sequence(
        [60, 62, 64],
        beats_per_bar=6,
        num_bars=1,
        tonic_pitch_class=0,
        beat_unit=8,
    )

    assert sum(is_chord_token(token) for token in sequence) == 12
