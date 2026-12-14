"""Tests for listening page timeline and source MIDI clock helpers."""

from __future__ import annotations

import mido
import pytest

from experiments.study.listen import normalize_events, source_clock


def test_listening_clock_preserves_tempo_and_meter_changes(tmp_path):
    source = tmp_path / "change.mid"
    midi = mido.MidiFile(ticks_per_beat=96)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.extend(
        [
            mido.MetaMessage("time_signature", numerator=6, denominator=8),
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.Message("note_on", note=60, velocity=90),
            mido.Message("note_off", note=60, time=144),
            mido.MetaMessage("set_tempo", tempo=1000000),
            mido.Message("note_on", note=65, velocity=90),
            mido.Message("note_off", note=65, time=144),
            mido.MetaMessage("time_signature", numerator=3, denominator=4),
            mido.Message("note_on", note=67, velocity=90),
            mido.Message("note_off", note=67, time=240),
        ]
    )
    midi.save(source)

    clock = source_clock(source)
    assert clock["quarters"] == 5.5
    assert clock["seconds"] == pytest.approx(4.75)
    assert clock["bars"] == [{"q": 0, "number": 1}, {"q": 3, "number": 2}]
    assert clock["tempo"] == [
        {"q": 0, "seconds": 0, "tempo": 500000},
        {"q": 1.5, "seconds": 0.75, "tempo": 1000000},
    ]


def test_timeline_merges_reattacks_without_losing_them():
    rows = [
        {"events": [(0, 1.5, "F"), (1.5, 3, "F"), (3, 5.5, "Fm")]},
        {
            "events": [
                {"onset_quarter": 0, "offset_quarter": 1.5, "chord": "F"},
                {"onset_quarter": 1.5, "offset_quarter": 3, "chord": "F"},
                {"onset_quarter": 3, "offset_quarter": 5.5, "chord": "Fm"},
            ]
        },
    ]
    for row in rows:
        events, regions = normalize_events(row)
        assert len(events) == 3
        assert [event["a"] for event in events] == [0, 1.5, 3]
        assert regions == [
            {"a": 0, "b": 3, "chord": "F"},
            {"a": 3, "b": 5.5, "chord": "Fm"},
        ]
