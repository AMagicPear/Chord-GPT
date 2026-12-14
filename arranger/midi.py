"""MIDI adapter. Tick conversion follows the notated denominator, including 6/8."""

from bisect import bisect_right
from collections import defaultdict, deque
from pathlib import Path

import mido
import numpy as np

from .data import SHAPES
from .decode import harmonize, symbol
from .pulse import paired


class MeterMap:
    def __init__(self, midi):
        changes = {0: (4, 4)}
        for track in midi.tracks:
            tick = 0
            for msg in track:
                tick += msg.time
                if msg.type == "time_signature":
                    changes[tick] = msg.numerator, msg.denominator
        self.ticks, self.beats, self.rates, self.meters = [], [], [], []
        for tick, (num, den) in sorted(changes.items()):
            beat = self.to_beat(tick) if tick else 0
            self.ticks.append(tick)
            self.beats.append(beat)
            self.rates.append(midi.ticks_per_beat * 4 / den)
            self.meters.append(dict(beat=beat, beats_per_bar=num, beat_unit=den))

    def to_beat(self, tick):
        k = bisect_right(self.ticks, tick) - 1
        return self.beats[k] + (tick - self.ticks[k]) / self.rates[k]

    def to_tick(self, frame):
        k = bisect_right(self.beats, frame / 4) - 1
        return round(self.ticks[k] + (frame / 4 - self.beats[k]) * self.rates[k])


def read_melody(midi, track=None):
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Use a synchronous type 0 or 1 MIDI file with quarter-note ticks")
    meter = MeterMap(midi)
    if track is None:
        track = next(
            (
                i
                for i, t in enumerate(midi.tracks)
                if any(e.type == "note_on" and e.velocity and e.channel != 9 for e in t)
            ),
            None,
        )
    if track is None or not 0 <= track < len(midi.tracks):
        raise ValueError("No melody track found")
    active, notes = defaultdict(deque), []
    tick = 0
    for msg in midi.tracks[track]:
        tick += msg.time
        if msg.type not in ("note_on", "note_off") or msg.channel == 9:
            continue
        key = msg.channel, msg.note
        if msg.type == "note_on" and msg.velocity:
            active[key].append(tick)
        elif active[key]:
            start = active[key].popleft()
            if start < tick:
                notes.append((start, msg.note, tick))
    if not notes:
        raise ValueError("Expected pitched notes with paired note-on and note-off events")
    # A simultaneous stack contributes its highest note. Leave the actual input intact.
    top = {}
    for start, pitch, end in sorted(notes):
        top[start] = dict(
            onset=meter.to_beat(start),
            offset=meter.to_beat(end),
            pitch_class=pitch % 12,
            octave=pitch // 12,
        )
    frames = max(1, round(meter.to_beat(tick) * 4))
    return list(top.values()), meter, frames, track, tick


def voicing(root, quality, last):
    """Bass plus a compact upper voicing. Prefer common tones and small movements."""
    tones = np.cumsum((0,) + list(SHAPES.values())[quality])
    pcs = sorted({int((root + value) % 12) for value in tones})
    choices = []
    for low in range(47, 57):
        if low % 12 in pcs:
            voices = sorted(low + (pc - low) % 12 for pc in pcs)
            cost = 0.35 * abs(np.mean(voices) - 56) + max(0, voices[-1] - 63)
            if last:
                for group, other in ((last, voices), (voices, last)):
                    cost += sum(min(abs(v - u) for u in other) for v in group) / len(group)
            choices.append((cost, voices))
    return 35 + (root - 35) % 12, min(choices)[1]


def write_midi(midi, chords, meter, end_tick, dest, *, bars_per_attack=1):
    used = {m.channel for track in midi.tracks for m in track if hasattr(m, "channel")}
    channel = next((c for c in range(16) if c != 9 and c not in used), None)
    if channel is None:
        raise ValueError("No free MIDI channel for accompaniment")
    output = mido.MidiFile(type=1, ticks_per_beat=midi.ticks_per_beat)
    output.tracks.extend(midi.tracks)
    track = output.add_track("Harmony")
    track.append(mido.Message("program_change", program=0, channel=channel))
    last, tick = [], 0
    for a, b, root, quality in chords:
        bass, last = voicing(root, quality, last)
        start, end = meter.to_tick(a), min(end_tick, meter.to_tick(b))
        if end <= start:
            continue
        track.append(mido.MetaMessage("marker", text=symbol(root, quality), time=start - tick))
        tick = start
        # Grouped short bars also share one bass attack when the harmony holds.
        for i in range(a + 1, b + 1):
            k = bisect_right(meter.beats, i / 4) - 1
            bar = meter.meters[k]["beats_per_bar"] * 4 * bars_per_attack
            if i == b or (i - round(meter.beats[k] * 4)) % bar == 0:
                stop = min(meter.to_tick(i), end)
                if stop <= tick:
                    continue
                for note in [bass] + last:
                    track.append(
                        mido.Message(
                            "note_on",
                            note=note,
                            channel=channel,
                            velocity=53 if note == bass else 42,
                        )
                    )
                for note in [bass] + last:
                    track.append(
                        mido.Message(
                            "note_off", note=note, channel=channel, velocity=0, time=stop - tick
                        )
                    )
                    tick = stop
    track.append(mido.MetaMessage("end_of_track", time=end_tick - tick))
    output.save(dest)


def arrange(source, dest, track=None, *, rhythm="free"):
    if Path(source).resolve() == Path(dest).resolve():
        raise ValueError("Choose an output path distinct from the source")
    midi = mido.MidiFile(source)
    notes, meter, frames, track, end = read_melody(midi, track)
    chords = harmonize(notes, meter.meters, frames, rhythm=rhythm)
    grouped = rhythm == "adaptive" and paired(notes, meter.meters, frames)
    write_midi(midi, chords, meter, end, dest, bars_per_attack=2 if grouped else 1)
    return [
        dict(
            start_tick=meter.to_tick(a), end_tick=min(meter.to_tick(b), end), chord=symbol(root, q)
        )
        for a, b, root, q in chords
    ]
