"""Optimal Dynamic-Programming Voice-Leading & MIDI Rendering Engine.

Given a chord progression [(onset_beat, offset_beat, chord_id, bass_pc), ...]
and the melody notes, generates idiomatic, smooth piano/pad voicings:
  1. Smooth bass voice in [36, 55] respecting the predicted inversion / bass_pc.
  2. Smooth 3- or 4-note upper-structure voicings in [48, 69] selected by exact
     Viterbi DP to minimize voice-leading motion (maximizing common tones &
     stepwise motion) while staying cleanly below the melody register.
  3. Embeds standard MIDI lyric/text chord symbols ('Am7', 'G/B', etc.) and
     preserves the exact original melody timing/velocities when harmonizing
     an existing MIDI file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .vocab import (
    CANONICAL_QUALITIES,
    NO_BASS_ID,
    NO_CHORD_ID,
    NUM_QUALITIES,
    chord_to_symbol,
    decode_chord_id,
)


@dataclass
class ChordEvent:
    onset_beat: float
    offset_beat: float
    chord_id: int
    bass_pc: int


def grid_to_chord_events(
    chord_id: np.ndarray,
    chord_bass: np.ndarray,
    chord_onset: np.ndarray | None,
    stride: int = 2,
    frames_per_beat: int = 4,
) -> list[ChordEvent]:
    """Convert stride-aligned chord arrays into clean contiguous ChordEvent spans."""
    L = len(chord_id)
    if L == 0:
        return []
    step_beats = stride / float(frames_per_beat)
    events: list[ChordEvent] = []
    cur_c = int(chord_id[0])
    cur_b = int(chord_bass[0]) if chord_bass is not None else (cur_c // NUM_QUALITIES if cur_c < NO_CHORD_ID else NO_BASS_ID)
    cur_start = 0

    for t in range(1, L):
        c = int(chord_id[t])
        b = int(chord_bass[t]) if chord_bass is not None else (c // NUM_QUALITIES if c < NO_CHORD_ID else NO_BASS_ID)
        is_new = (c != cur_c) or (b != cur_b)
        if chord_onset is not None and chord_onset[t] > 0:
            is_new = True
        if is_new:
            if cur_c < NO_CHORD_ID:
                events.append(ChordEvent(cur_start * step_beats, t * step_beats, cur_c, cur_b))
            cur_c, cur_b, cur_start = c, b, t

    if cur_c < NO_CHORD_ID:
        events.append(ChordEvent(cur_start * step_beats, L * step_beats, cur_c, cur_b))
    return events


def _candidate_bass_notes(bass_pc: int, lo: int = 36, hi: int = 55) -> list[int]:
    notes = [p for p in range(lo, hi + 1) if p % 12 == bass_pc]
    return notes if notes else [36 + bass_pc]


def _candidate_upper_voicings(
    root_pc: int,
    qual_id: int,
    lo: int = 48,
    hi: int = 69,
    max_span: int = 15,
) -> list[tuple[int, ...]]:
    """Generate clean close & open voicings of a chord within [lo, hi]."""
    q = CANONICAL_QUALITIES[qual_id]
    # Core pitch classes: root + quality pcs (cap at 4 notes for clean clarity; keep 3rd/7th/9th over 5th if 5+ notes)
    rel_pcs = [0] + list(q.pcs)
    if len(rel_pcs) > 4:
        # Drop pure 5th (7) first if chord has 5+ tones (standard jazz/pop voicing rule!)
        rel_pcs = [pc for pc in rel_pcs if pc != 7][:4]
    target_pcs = sorted({(root_pc + pc) % 12 for pc in rel_pcs})
    n_voices = len(target_pcs)

    # Enumerate inversions of target_pcs across octaves in [lo, hi]
    voicings: set[tuple[int, ...]] = set()
    for start_oct in range(lo // 12 - 1, hi // 12 + 1):
        base = start_oct * 12
        for inv in range(n_voices):
            rotated = target_pcs[inv:] + target_pcs[:inv]
            notes: list[int] = []
            cur = base + rotated[0]
            notes.append(cur)
            for pc in rotated[1:]:
                nxt = cur + ((pc - (cur % 12)) % 12)
                if nxt == cur:
                    nxt += 12
                notes.append(nxt)
                cur = nxt
            if notes[0] >= lo and notes[-1] <= hi and (notes[-1] - notes[0]) <= max_span:
                voicings.add(tuple(notes))
            # Also add drop-2 open voicing if 4 voices
            if n_voices == 4:
                d2 = sorted([notes[0], notes[1], notes[2] - 12, notes[3]])
                if d2[0] >= lo - 3 and d2[-1] <= hi and (d2[-1] - d2[0]) <= 19:
                    voicings.add(tuple(d2))

    if not voicings:
        # Fallback close root-position around C4 (60)
        base = 48 + root_pc
        notes = [base] + [base + iv for iv in q.intervals[:3]]
        voicings.add(tuple(notes))
    return sorted(voicings)


def _voicing_distance(v1: tuple[int, ...], v2: tuple[int, ...]) -> float:
    """Minimum-motion voice-leading distance between two sorted pitch tuples."""
    # Match each note in v2 to its nearest note in v1 and vice versa (symmetric Chamfer-L1)
    d12 = sum(min(abs(a - b) for b in v2) for a in v1) / max(1, len(v1))
    d21 = sum(min(abs(b - a) for a in v1) for b in v2) / max(1, len(v2))
    # Also compare sorted top and bottom voice motion (outer-voice smoothness!)
    outer = 0.35 * (abs(v1[0] - v2[0]) + abs(v1[-1] - v2[-1]))
    return 0.5 * (d12 + d21) + outer


def voice_chord_progression(
    events: list[ChordEvent],
    melody_notes: list[dict[str, Any]] | None = None,
    *,
    bass_center: float = 45.0,
    upper_center: float = 59.0,
) -> list[tuple[ChordEvent, int, tuple[int, ...]]]:
    """Compute globally optimal voice-led (event, bass_midi, upper_voicing_tuple) via DP."""
    if not events:
        return []

    # Compute local melody floor per chord event so accompaniment stays cleanly below melody
    mel_floors: list[float] = []
    for ev in events:
        if melody_notes:
            active_m = [
                int(n.get("midi", 60 + int(n.get("octave", 0)) * 12 + int(n["pitch_class"]) % 12))
                for n in melody_notes
                if float(n["onset"]) < ev.offset_beat and float(n["offset"]) > ev.onset_beat
            ]
            mel_floors.append(float(min(active_m)) if active_m else 72.0)
        else:
            mel_floors.append(72.0)

    # 1. Optimal bass line via DP
    bass_cands: list[list[int]] = []
    for ev in events:
        r, _ = decode_chord_id(ev.chord_id)
        b_pc = ev.bass_pc if 0 <= ev.bass_pc < 12 else r
        bass_cands.append(_candidate_bass_notes(b_pc))

    n = len(events)
    b_dp = [np.zeros((len(c),), dtype=np.float64) for c in bass_cands]
    b_back = [np.zeros((len(c),), dtype=np.int32) for c in bass_cands]
    for j, note in enumerate(bass_cands[0]):
        b_dp[0][j] = 0.25 * abs(note - bass_center)
    for i in range(1, n):
        for j, note in enumerate(bass_cands[i]):
            unary = 0.15 * abs(note - bass_center)
            costs = [b_dp[i - 1][k] + abs(note - bass_cands[i - 1][k]) + unary for k in range(len(bass_cands[i - 1]))]
            best_k = int(np.argmin(costs))
            b_dp[i][j] = costs[best_k]
            b_back[i][j] = best_k

    chosen_bass = [0] * n
    cur_idx = int(np.argmin(b_dp[-1]))
    for i in range(n - 1, -1, -1):
        chosen_bass[i] = bass_cands[i][cur_idx]
        cur_idx = int(b_back[i][cur_idx])

    # 2. Optimal upper-structure voicing via DP
    up_cands: list[list[tuple[int, ...]]] = []
    for i, ev in enumerate(events):
        r, q = decode_chord_id(ev.chord_id)
        hi = min(72, max(60, int(mel_floors[i]) - 2))
        lo = max(48, chosen_bass[i] + 5)
        if lo > hi - 7:
            lo = max(46, hi - 10)
        up_cands.append(_candidate_upper_voicings(r, q, lo=lo, hi=hi))

    u_dp = [np.zeros((len(c),), dtype=np.float64) for c in up_cands]
    u_back = [np.zeros((len(c),), dtype=np.int32) for c in up_cands]
    for j, v in enumerate(up_cands[0]):
        mean_p = sum(v) / len(v)
        clash = max(0.0, v[-1] - (mel_floors[0] - 2.0)) * 2.0
        u_dp[0][j] = 0.2 * abs(mean_p - upper_center) + clash
    for i in range(1, n):
        for j, v in enumerate(up_cands[i]):
            mean_p = sum(v) / len(v)
            clash = max(0.0, v[-1] - (mel_floors[i] - 2.0)) * 2.0
            unary = 0.15 * abs(mean_p - upper_center) + clash
            costs = [
                u_dp[i - 1][k] + _voicing_distance(up_cands[i - 1][k], v) + unary
                for k in range(len(up_cands[i - 1]))
            ]
            best_k = int(np.argmin(costs))
            u_dp[i][j] = costs[best_k]
            u_back[i][j] = best_k

    chosen_up: list[tuple[int, ...]] = [()] * n
    cur_idx = int(np.argmin(u_dp[-1]))
    for i in range(n - 1, -1, -1):
        chosen_up[i] = up_cands[i][cur_idx]
        cur_idx = int(u_back[i][cur_idx])

    return [(events[i], chosen_bass[i], chosen_up[i]) for i in range(n)]


def write_harmonized_midi(
    out_path: str | Path,
    events: list[ChordEvent],
    *,
    source_midi_path: str | Path | None = None,
    melody_notes: list[dict[str, Any]] | None = None,
    bpm: float = 110.0,
    chord_velocity: int = 66,
    bass_velocity: int = 74,
    melody_velocity: int = 92,
    use_flats: bool = False,
) -> Path:
    """Render a clean 2-track MIDI (original melody + smoothly voice-led chords & bass)."""
    import mido

    voiced = voice_chord_progression(events, melody_notes=melody_notes)

    if source_midi_path is not None:
        src = mido.MidiFile(str(source_midi_path))
        tpb = src.ticks_per_beat
        out_mid = mido.MidiFile(ticks_per_beat=tpb)
        # Copy original tracks intact (preserving tempo, time signature, exact melody expression!)
        for tr in src.tracks:
            out_mid.tracks.append(tr.copy())
    else:
        tpb = 480
        out_mid = mido.MidiFile(ticks_per_beat=tpb)
        mel_tr = mido.MidiTrack()
        mel_tr.append(mido.MetaMessage("track_name", name="Melody", time=0))
        mel_tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
        mel_tr.append(mido.Message("program_change", channel=0, program=0, time=0))
        if melody_notes:
            raw_msgs: list[tuple[int, int, mido.Message]] = []
            for n in melody_notes:
                st = max(0, int(round(float(n["onset"]) * tpb)))
                en = max(st + 1, int(round(float(n["offset"]) * tpb)))
                pitch = int(n.get("midi", 60 + int(n.get("octave", 0)) * 12 + int(n["pitch_class"]) % 12))
                raw_msgs.append((st, 1, mido.Message("note_on", channel=0, note=pitch, velocity=melody_velocity, time=0)))
                raw_msgs.append((en, 0, mido.Message("note_off", channel=0, note=pitch, velocity=0, time=0)))
            raw_msgs.sort(key=lambda x: (x[0], x[1]))
            prev_t = 0
            for t, _, msg in raw_msgs:
                msg.time = t - prev_t
                mel_tr.append(msg)
                prev_t = t
        out_mid.tracks.append(mel_tr)

    # Keep source instruments' program changes and expression independent.
    used_channels = {msg.channel for track in out_mid.tracks for msg in track if hasattr(msg, "channel")}
    chord_channel = next((c for c in range(16) if c != 9 and c not in used_channels), None)
    if chord_channel is None:
        raise ValueError("No free MIDI channel for accompaniment")
    # Build Chord Accompaniment track (Acoustic Grand / Electric Piano)
    chord_tr = mido.MidiTrack()
    chord_tr.append(mido.MetaMessage("track_name", name="EquiHarm Chords", time=0))
    chord_tr.append(mido.Message("program_change", channel=chord_channel, program=0, time=0))

    raw_c_msgs: list[tuple[int, int, Any]] = []
    for ev, bass_midi, upper in voiced:
        st = max(0, int(round(ev.onset_beat * tpb)))
        # Tiny 1/32nd beat release gap before next chord so repeated notes re-articulate cleanly
        en = max(st + 1, int(round(ev.offset_beat * tpb)) - max(1, tpb // 32))
        sym = chord_to_symbol(ev.chord_id, bass_pc=ev.bass_pc, use_flats=use_flats)
        raw_c_msgs.append((st, 0, mido.MetaMessage("text", text=sym, time=0)))

        # Deduplicate pitches while keeping distinct bass velocity
        pitches = [(bass_midi, bass_velocity)]
        for p in upper:
            if p != bass_midi:
                pitches.append((p, chord_velocity))
        for p, vel in pitches:
            raw_c_msgs.append((st, 2, mido.Message("note_on", channel=chord_channel, note=int(p), velocity=vel, time=0)))
            raw_c_msgs.append((en, 1, mido.Message("note_off", channel=chord_channel, note=int(p), velocity=0, time=0)))

    raw_c_msgs.sort(key=lambda x: (x[0], x[1]))
    prev_t = 0
    for t, _, msg in raw_c_msgs:
        msg.time = t - prev_t
        chord_tr.append(msg)
        prev_t = t
    out_mid.tracks.append(chord_tr)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_mid.save(str(out_path))
    return out_path
